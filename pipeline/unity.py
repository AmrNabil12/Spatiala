"""Stage generated .glb models and launch Unity + the hand-gesture bridge."""
from __future__ import annotations

import ctypes
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Sequence

from .config import DEFAULT_UNITY_PROJECT, PROJECT_DIR, UNITY_EXPORT_DIR, safe_name

logger = logging.getLogger(__name__)


def find_unity_editor(explicit: str | None = None) -> Path:
    """Resolve Unity.exe: explicit arg > UNITY_EDITOR_PATH env > Unity Hub installs > PATH."""
    for candidate in (explicit, os.environ.get("UNITY_EDITOR_PATH"), shutil.which("Unity")):
        if candidate and Path(candidate).is_file():
            return Path(candidate)

    hub_root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Unity" / "Hub" / "Editor"
    installs = sorted(hub_root.glob("*/Editor/Unity.exe"), reverse=True)
    if installs:
        return installs[0]
    raise FileNotFoundError(
        "Unity.exe not found. Pass --unity-path or set UNITY_EDITOR_PATH."
    )


def stage_glb_for_unity(
    results: Sequence[object],
    export_dir: Path = UNITY_EXPORT_DIR,
) -> list[Path]:
    """Atomically copy generated .glb files into the Unity watch folder."""
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    staged: list[Path] = []
    for result in results:
        glb_path = getattr(result, "glb_path", None)
        if not glb_path:
            continue
        src = Path(glb_path)
        if src.suffix.lower() != ".glb" or not src.is_file():
            continue

        name = safe_name(getattr(result, "name", None) or src.stem)
        dest = export_dir / f"{name}.glb"
        if src.resolve() == dest.resolve():
            staged.append(dest)
            continue
        tmp = export_dir / f".{name}.{uuid.uuid4().hex}.tmp"
        try:
            shutil.copyfile(src, tmp)
            os.replace(tmp, dest)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        staged.append(dest)

    return staged


def _is_unity_project_open(project_path: Path) -> bool:
    """Return True if Unity appears to already have this project open."""
    lockfile = Path(project_path) / "Temp" / "UnityLockfile"
    if not lockfile.exists():
        return False

    if os.name == "nt":
        # A stale lock after a crash and another unrelated editor must not
        # suppress launch. Unity opens this file with exclusive sharing.
        try:
            with lockfile.open("rb"):
                return False
        except FileNotFoundError:
            return False
        except OSError:
            return True
    return True


def _is_pid_running(pid: int) -> bool:
    """Check whether a process with the given PID is still active."""
    if pid <= 0:
        return False
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        process_query_limited_information = 0x1000
        still_active = 259
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(exit_code)):
                return exit_code.value == still_active
            return False
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _background_options() -> dict:
    # Do not attach a console or inherit pipes from the generation process.
    options = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    return options


def _player_running(project: Path) -> bool:
    # The player holds this file exclusively. A crash releases the handle.
    try:
        with (project / "Build" / "SpatialViewer.lock").open("rb"):
            return False
    except PermissionError:
        return True
    except FileNotFoundError:
        return False


def _ensure_player(project: Path, unity_path: str | None) -> Path:
    """Build once, then reuse the player until Unity sources change."""
    player = project / "Build" / "SpatialViewer.exe"
    data = player.parent / "SpatialViewer_Data" / "globalgamemanagers"
    stamp = player.with_suffix(".built")
    if player.is_file() and data.is_file() and stamp.is_file():
        built = stamp.stat().st_mtime_ns
        if all(path.stat().st_mtime_ns <= built
               for folder in ("Assets", "Packages", "ProjectSettings")
               for path in (project / folder).rglob("*") if path.is_file()):
            return player
    if _is_unity_project_open(project):
        raise RuntimeError("Save and close the Unity project for its first player build, "
                           "or select SpatialViewer > Build Windows Player in the Editor.")
    log = project / "Logs" / "player-build.log"
    log.parent.mkdir(exist_ok=True)
    logger.info("Building full-screen SpatialViewer in the background. Log: %s", log)
    result = subprocess.run([
        str(find_unity_editor(unity_path)), "-batchmode", "-quit", "-projectPath", str(project),
        "-buildTarget", "Win64", "-executeMethod", "SpatialViewer.Editor.SpatialViewerBuild.BuildWindows",
        "-logFile", str(log),
    ], **_background_options())
    if result.returncode or not player.is_file() or not data.is_file():
        raise RuntimeError(f"Unity could not build SpatialViewer. See {log}")
    return player


def start_gesture_bridge(
    export_dir: Path = UNITY_EXPORT_DIR,
    udp_host: str = "127.0.0.1",
    udp_port: int = 5055,
    no_preview: bool = True,
    follow_unity: bool = True,
    camera: int = 0,
) -> subprocess.Popen | None:
    """Start hand_gesture_bridge.py unless an instance is already running."""
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    pid_file = export_dir / ".gesture_bridge.pid"

    if pid_file.is_file():
        try:
            existing_pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError, OverflowError):
            existing_pid = 0
        if _is_pid_running(existing_pid):
            logger.info("Hand-gesture bridge already running (PID %d)", existing_pid)
            return None
        pid_file.unlink(missing_ok=True)

    venv_python = PROJECT_DIR / "venv" / "Scripts" / "python.exe"
    python_exe = str(venv_python) if venv_python.is_file() else sys.executable

    cmd = [
        python_exe,
        str(PROJECT_DIR / "hand_gesture_bridge.py"),
        "--host",
        udp_host,
        "--port",
        str(udp_port),
        "--export-dir",
        str(export_dir.resolve()),
    ]
    cmd.append("--worker")
    if follow_unity:
        cmd.append("--follow-unity")
    # Kept as a CLI/API compatibility flag. The viewer always owns the UI.
    cmd.extend(["--no-preview", "--camera", str(camera)])

    popen_kwargs = _background_options()
    popen_kwargs["cwd"] = str(PROJECT_DIR)

    logger.info("Launching hand-gesture bridge: %s", " ".join(cmd))
    proc = subprocess.Popen(cmd, **popen_kwargs)
    # The bridge publishes its PID after successful inference and delivery,
    # not merely after spawning the Windows venv launcher.
    deadline = time.monotonic() + 60
    while not pid_file.is_file():
        if proc.poll() is not None:
            raise RuntimeError(f"Gesture bridge exited during startup. See {export_dir / 'gesture_bridge.log'}")
        if time.monotonic() >= deadline:
            raise TimeoutError("Gesture bridge is still starting. Check the camera and gesture_bridge.log.")
        time.sleep(.1)
    return proc


def _wait_for_unity_model_loaded(
    export_dir: Path,
    expected_glb: Path,
    request_id: str,
    timeout_seconds: float = 90.0,
    poll_interval: float = 0.4,
    player: subprocess.Popen | None = None,
) -> dict | None:
    """Wait until GlbFolderWatcher writes .model_loaded confirming expected_glb is displayed."""
    markers = (export_dir / ".model_loaded", export_dir / ".model_failed")
    expected_path = expected_glb.resolve()
    deadline = time.monotonic() + max(0.0, timeout_seconds)

    while True:
        for marker in markers:
            if not marker.is_file():
                continue
            try:
                data = json.loads(marker.read_text(encoding="utf-8"))
                if (isinstance(data, dict) and data.get("request_id") == request_id
                        and Path(data["glb"]).resolve() == expected_path):
                    if marker.name == ".model_failed":
                        raise RuntimeError(f"Unity viewer failed: {data.get('error', expected_glb)}")
                    return data
            except (OSError, ValueError, KeyError, TypeError):
                pass

        if player is not None and player.poll() is not None:
            raise RuntimeError("SpatialViewer closed before the requested model loaded.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(poll_interval, remaining))


def _atomic_text(path: Path, text: str) -> None:
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def open_in_unity(
    results: Sequence[object],
    unity_path: str | None = None,
    project_path: Path | str = DEFAULT_UNITY_PROJECT,
    export_dir: Path = UNITY_EXPORT_DIR,
    launch_gestures: bool = True,
    no_preview: bool = True,
    wait_for_load: bool = True,
    load_timeout: float = 240.0,
    camera: int = 0,
    udp_host: str = "127.0.0.1",
    udp_port: int = 5055,
) -> dict:
    """Stage .glb output for Unity, open & load it in Unity, then start gesture control."""
    if not results:
        raise ValueError("No models to open.")

    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    project = Path(project_path).resolve()
    if not project.is_dir():
        raise FileNotFoundError(f"Unity viewer project not found: {project}")
    request_id = uuid.uuid4().hex

    staged = stage_glb_for_unity(results, export_dir)
    if not staged:
        raise ValueError("No .glb models found in results to open in Unity.")

    open_req = export_dir / ".open_request"
    unity_proc: subprocess.Popen | None = None
    standalone = os.name == "nt" and (project / "Assets/Scripts/SpatialViewerBuild.cs").is_file()
    already_open = _player_running(project) if standalone else _is_unity_project_open(project)
    if not already_open:
        unity_exe = _ensure_player(project, unity_path) if standalone else find_unity_editor(unity_path)

    # External projects and custom export directories need the same watch
    # path as the client. Keep machine-specific paths out of Unity assets.
    settings = project / "UserSettings" / "SpatialViewerExport.txt"
    if export_dir.resolve() != project.parent / "unity_export" or settings.exists():
        settings.parent.mkdir(exist_ok=True)
        _atomic_text(settings, str(export_dir.resolve()))
    _atomic_text(open_req, json.dumps({
        "request_id": request_id,
        "gestures": launch_gestures,
        "standalone": standalone,
        "project": str(project),
        "glb": str(staged[-1].resolve()),
    }, ensure_ascii=False))

    if standalone and not already_open:
        unity_proc = subprocess.Popen([str(unity_exe), "-screen-fullscreen", "1", "-window-mode", "borderless"])
        logger.info("Started SpatialViewer (PID %d)", unity_proc.pid)
    elif not already_open:
        unity_proc = subprocess.Popen(
            [
                str(unity_exe),
                "-projectPath",
                str(project),
                "-executeMethod",
                "SpatialViewer.Editor.SpatialViewerAutoPlay.OpenAndPlay",
            ]
        )
        logger.info("Started Unity Editor (PID %d) for project %s", unity_proc.pid, project)
    else:
        logger.info("Unity viewer is already open; staged %s for hot-load.", staged[-1].name)

    model_loaded = False
    if wait_for_load or launch_gestures:
        logger.info("Waiting for Unity to open and load %s...", staged[-1].name)
        confirmation = _wait_for_unity_model_loaded(
            export_dir,
            staged[-1],
            request_id=request_id,
            timeout_seconds=load_timeout,
            player=unity_proc if standalone else None,
        )
        if not confirmation:
            raise TimeoutError(
                f"Unity did not confirm {staged[-1]} within {load_timeout:g}s. "
                "Check the Unity Console and the SpatialViewer scene. Gestures were not started."
            )
        model_loaded = True
        if udp_host == "127.0.0.1" and udp_port == 5055:
            udp_port = confirmation.get("udp_port") or udp_port
        logger.info("Unity confirmed %s", staged[-1].name)

    gesture_proc: subprocess.Popen | None = None
    if launch_gestures:
        gesture_proc = start_gesture_bridge(
            export_dir=export_dir, no_preview=no_preview, follow_unity=True,
            camera=camera, udp_host=udp_host, udp_port=udp_port,
        )
        if gesture_proc is not None:
            logger.info("Started hand-gesture bridge (PID %d)", gesture_proc.pid)

    return {
        "staged": staged,
        "unity_proc": unity_proc,
        "gesture_proc": gesture_proc,
        "model_loaded": model_loaded,
    }
