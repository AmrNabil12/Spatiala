"""Double-click to open the latest staged model, or drop a GLB onto this launcher."""
import ctypes
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    model = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else max(
        (root / "unity_export").glob("*.glb"), key=lambda path: path.stat().st_mtime_ns, default=None
    )
    if not model or model.suffix.lower() != ".glb" or not model.is_file():
        raise ValueError("Drop a GLB onto SpatialViewer.pyw or generate a model first.")
    python = root / "venv/Scripts/python.exe"
    if not python.exists():
        raise FileNotFoundError("Install the project environment in venv first.")
    result = subprocess.run(
        [str(python), str(root / "hand_gesture_bridge.py"), "--glb", str(model)],
        cwd=root, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if result.returncode:
        raise RuntimeError(f"Viewer or camera startup failed. See {root / 'unity_export/gesture_bridge.log'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        ctypes.windll.user32.MessageBoxW(None, str(error), "SpatialViewer", 0x10)
