"""Automated integration & unit tests for RunPod TRELLIS.2 server and local pipeline."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import Trellis2Settings
from pipeline.trellis2_client import Trellis2RemoteReconstructor, Trellis2Result
from runpod.server import GenerationParams, create_app

DUMMY_GLB_BYTES = b"glTF\x02\x00\x00\x00\x1c\x00\x00\x00\x00\x00\x00\x00JSON{}"


def _make_png_bytes(color: tuple[int, int, int, int] = (200, 80, 40, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (32, 32), color).save(buf, format="PNG")
    return buf.getvalue()


class FakeEngine:
    """In-memory mock matching runpod.server.InferenceEngine."""

    def __init__(
        self,
        status: str = "ready",
        error: str | None = None,
        fail_generation: bool = False,
        glb_bytes: bytes = DUMMY_GLB_BYTES,
    ) -> None:
        self.status = status
        self.stage = status
        self.error = error
        self.model_id = "microsoft/TRELLIS.2-4B"
        self.gpu_name = "NVIDIA RTX 4090 (Mock)"
        self.vram_gb = 24.0
        self.low_vram = True
        self.fail_generation = fail_generation
        self.glb_bytes = glb_bytes
        self.calls: list[tuple[tuple[int, int], str, GenerationParams]] = []

    def start_loading(self) -> None:
        pass

    def health_info(self) -> dict:
        return {
            "status": self.status,
            "stage": self.stage,
            "model_id": self.model_id,
            "gpu": self.gpu_name,
            "vram_gb": self.vram_gb,
            "low_vram": self.low_vram,
            "error": self.error,
        }

    def generate_glb(self, image: Image.Image, params: GenerationParams, out_path: Path) -> Path:
        self.calls.append((image.size, image.mode, params))
        if self.fail_generation:
            raise RuntimeError("Simulated CUDA OOM")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(self.glb_bytes)
        return out_path


class TestRunPodServer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.jobs_dir = Path(self.tmp.name) / "jobs"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_health_states(self) -> None:
        for state, err in (("loading", None), ("ready", None), ("error", "HF 403 gated")):
            engine = FakeEngine(status=state, error=err)
            app = create_app(engine=engine, jobs_dir=self.jobs_dir, api_key="", autoload=False)
            with TestClient(app) as client:
                resp = client.get("/health")
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["status"], state)
                self.assertEqual(body["error"], err)
                self.assertEqual(body["model_id"], "microsoft/TRELLIS.2-4B")

    def test_api_key_enforcement(self) -> None:
        engine = FakeEngine(status="ready")
        app = create_app(engine=engine, jobs_dir=self.jobs_dir, api_key="secret-token", autoload=False)
        png = _make_png_bytes()

        with TestClient(app) as client:
            # /health stays accessible without auth
            self.assertEqual(client.get("/health").status_code, 200)

            # Missing or wrong key -> 401
            r_missing = client.post("/jobs", files={"image": ("chair.png", png, "image/png")})
            self.assertEqual(r_missing.status_code, 401)

            r_wrong = client.post(
                "/jobs",
                headers={"Authorization": "Bearer wrong"},
                files={"image": ("chair.png", png, "image/png")},
            )
            self.assertEqual(r_wrong.status_code, 401)

            # Bearer token accepted
            r_bearer = client.post(
                "/jobs",
                headers={"Authorization": "Bearer secret-token"},
                files={"image": ("chair.png", png, "image/png")},
            )
            self.assertEqual(r_bearer.status_code, 202)
            job_id = r_bearer.json()["job_id"]

            # X-API-Key accepted on polling
            r_poll = client.get(f"/jobs/{job_id}", headers={"X-API-Key": "secret-token"})
            self.assertEqual(r_poll.status_code, 200)

    def test_async_job_flow_and_sync_generate(self) -> None:
        engine = FakeEngine(status="ready")
        app = create_app(engine=engine, jobs_dir=self.jobs_dir, api_key="", autoload=False)
        png = _make_png_bytes()

        with TestClient(app) as client:
            submit = client.post(
                "/jobs",
                files={"image": ("chair.png", png, "image/png")},
                data={
                    "pipeline_type": "512",
                    "seed": "123",
                    "decimation_target": "150000",
                    "texture_size": "1024",
                    "remesh": "false",
                },
            )
            self.assertEqual(submit.status_code, 202)
            job_id = submit.json()["job_id"]

            # Poll until completed
            for _ in range(50):
                status_resp = client.get(f"/jobs/{job_id}")
                self.assertEqual(status_resp.status_code, 200)
                if status_resp.json()["status"] == "completed":
                    break
                time.sleep(0.02)
            self.assertEqual(status_resp.json()["status"], "completed")

            dl = client.get(f"/jobs/{job_id}/glb")
            self.assertEqual(dl.status_code, 200)
            self.assertEqual(dl.headers["content-type"], "model/gltf-binary")
            self.assertEqual(dl.content, DUMMY_GLB_BYTES)

            # Verify parsed parameters reached engine
            _, mode, params = engine.calls[0]
            self.assertEqual(mode, "RGBA")
            self.assertEqual(params.pipeline_type, "512")
            self.assertEqual(params.seed, 123)
            self.assertEqual(params.decimation_target, 150_000)
            self.assertEqual(params.texture_size, 1024)
            self.assertFalse(params.remesh)

            # Sync /generate endpoint
            sync_resp = client.post("/generate", files={"image": ("chair.png", png, "image/png")})
            self.assertEqual(sync_resp.status_code, 200)
            self.assertEqual(sync_resp.headers["content-type"], "model/gltf-binary")
            self.assertEqual(sync_resp.content, DUMMY_GLB_BYTES)

    def test_validation_and_error_cases(self) -> None:
        engine = FakeEngine(status="ready")
        app = create_app(engine=engine, jobs_dir=self.jobs_dir, api_key="", autoload=False)
        png = _make_png_bytes()

        with TestClient(app) as client:
            bad_pipe = client.post(
                "/jobs",
                files={"image": ("chair.png", png, "image/png")},
                data={"pipeline_type": "invalid_mode"},
            )
            self.assertEqual(bad_pipe.status_code, 422)

            bad_img = client.post(
                "/jobs",
                files={"image": ("not_an_image.txt", b"hello world", "text/plain")},
            )
            self.assertEqual(bad_img.status_code, 400)

            unknown = client.get("/jobs/doesnotexist")
            self.assertEqual(unknown.status_code, 404)

        # Loading engine: /jobs queues with loading_weights and auto-runs once ready; /generate -> 503
        loading_engine = FakeEngine(status="loading")
        loading_engine.stage = "downloading_or_loading_weights"
        loading_app = create_app(
            engine=loading_engine, jobs_dir=self.jobs_dir, api_key="", autoload=False
        )
        with TestClient(loading_app) as client:
            sync_resp = client.post("/generate", files={"image": ("chair.png", png, "image/png")})
            self.assertEqual(sync_resp.status_code, 503)

            submit_loading = client.post("/jobs", files={"image": ("chair.png", png, "image/png")})
            self.assertEqual(submit_loading.status_code, 202)
            loading_info = submit_loading.json()
            self.assertEqual(loading_info["status"], "loading_weights")
            self.assertEqual(loading_info["model_status"], "loading")
            queued_id = loading_info["job_id"]

            poll_loading = client.get(f"/jobs/{queued_id}").json()
            self.assertEqual(poll_loading["status"], "loading_weights")
            self.assertEqual(poll_loading["model_status"], "loading")

            # Simulate weights finishing load on the server
            loading_engine.stage = "ready"
            loading_engine.status = "ready"

            poll_done = None
            for _ in range(50):
                poll_done = client.get(f"/jobs/{queued_id}").json()
                if poll_done["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.02)
            self.assertIsNotNone(poll_done)
            self.assertEqual(poll_done["status"], "completed")
            self.assertEqual(len(loading_engine.calls), 1)

        # Errored engine -> 503 on /jobs
        error_app = create_app(
            engine=FakeEngine(status="error", error="HF 403 gated"),
            jobs_dir=self.jobs_dir,
            api_key="",
            autoload=False,
        )
        with TestClient(error_app) as client:
            resp = client.post("/jobs", files={"image": ("chair.png", png, "image/png")})
            self.assertEqual(resp.status_code, 503)

        # Failed job -> status=="failed" with error message
        fail_app = create_app(
            engine=FakeEngine(status="ready", fail_generation=True),
            jobs_dir=self.jobs_dir,
            api_key="",
            autoload=False,
        )
        with TestClient(fail_app) as client:
            submit = client.post("/jobs", files={"image": ("chair.png", png, "image/png")})
            self.assertEqual(submit.status_code, 202)
            job_id = submit.json()["job_id"]
            for _ in range(50):
                poll = client.get(f"/jobs/{job_id}").json()
                if poll["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.02)
            self.assertEqual(poll["status"], "failed")
            self.assertIn("Simulated CUDA OOM", poll["error"])

    def test_ping_states_and_unauthenticated_access(self) -> None:
        cases = (
            ("loading", None, 200),
            ("ready", None, 200),
            ("error", "HF 403 gated", 500),
        )
        for state, err, expected_code in cases:
            engine = FakeEngine(status=state, error=err)
            app = create_app(engine=engine, jobs_dir=self.jobs_dir, api_key="secret-token", autoload=False)
            with TestClient(app) as client:
                resp = client.get("/ping")
                self.assertEqual(resp.status_code, expected_code)
                if expected_code == 200:
                    self.assertEqual(resp.json(), {"status": "healthy", "model_status": state})
                else:
                    body = resp.json()
                    self.assertEqual(body["status"], "error")
                    self.assertEqual(body["error"], err)

    def test_multiworker_shared_disk_job_tracking_and_invalid_job_id(self) -> None:
        app_a = create_app(engine=FakeEngine(status="ready"), jobs_dir=self.jobs_dir, api_key="", autoload=False)
        app_b = create_app(engine=FakeEngine(status="ready"), jobs_dir=self.jobs_dir, api_key="", autoload=False)
        png = _make_png_bytes()

        with TestClient(app_a) as client_a, TestClient(app_b) as client_b:
            submit = client_a.post("/jobs", files={"image": ("chair.png", png, "image/png")})
            self.assertEqual(submit.status_code, 202)
            job_id = submit.json()["job_id"]

            # Poll and download from worker B (no shared in-memory state)
            poll = None
            for _ in range(50):
                poll_resp = client_b.get(f"/jobs/{job_id}")
                self.assertEqual(poll_resp.status_code, 200)
                poll = poll_resp.json()
                if poll["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.02)

            self.assertIsNotNone(poll)
            self.assertEqual(poll["status"], "completed")
            self.assertGreaterEqual(poll["elapsed_s"], 0.0)

            dl = client_b.get(f"/jobs/{job_id}/glb")
            self.assertEqual(dl.status_code, 200)
            self.assertEqual(dl.content, DUMMY_GLB_BYTES)

            # Malformed / non-hex job IDs return 404 without filesystem traversal
            self.assertEqual(client_b.get("/jobs/not-a-valid-job").status_code, 404)
            self.assertEqual(client_b.get("/jobs/..%2F..%2Fetc/glb").status_code, 404)


    def test_decode_uploaded_image_preserves_size_for_upstream_preprocessing(self) -> None:
        from runpod.server import _decode_uploaded_image

        buf = io.BytesIO()
        Image.new("RGB", (3072, 1536), (50, 100, 150)).save(
            buf, format="PNG"
        )
        decoded = _decode_uploaded_image(buf.getvalue())
        self.assertEqual(decoded.size, (3072, 1536))
        self.assertEqual(decoded.getpixel((3000, 1500)), (50, 100, 150))


class TestLocalClientAndIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_generate_cli_parse_args(self) -> None:
        import generate

        with patch.object(sys, "argv", ["generate.py", "examples/chair.png"]):
            args = generate.parse_args()
            self.assertEqual(args.backend, "trellis2")
            self.assertEqual(args.images, [Path("examples/chair.png")])
            self.assertFalse(args.no_unity)
            self.assertFalse(args.no_gestures)

        with patch.object(
            sys,
            "argv",
            [
                "generate.py",
                "--backend",
                "trellis2",
                "--endpoint-id",
                "abc123456789",
                "--pipeline-type",
                "1536_cascade",
                "--seed",
                "99",
                "--decimation-target",
                "500000",
                "--trellis-texture-size",
                "4096",
                "--no-remesh",
                "--no-unity",
                "--no-gestures",
                "--unity-project",
                r"C:\Custom\UnityProject",
                "examples/chair.png",
            ],
        ):
            args = generate.parse_args()
            self.assertEqual(args.backend, "trellis2")
            self.assertEqual(args.endpoint_id, "abc123456789")
            self.assertEqual(args.pipeline_type, "1536_cascade")
            self.assertEqual(args.seed, 99)
            self.assertEqual(args.decimation_target, 500_000)
            self.assertEqual(args.trellis_texture_size, 4096)
            self.assertTrue(args.no_remesh)
            self.assertTrue(args.no_unity)
            self.assertTrue(args.no_gestures)
            self.assertEqual(args.unity_project, Path(r"C:\Custom\UnityProject"))

    @unittest.skipUnless(os.name == "nt", "Windows standalone player")
    def test_fullscreen_launch_build_cache_and_hotload(self) -> None:
        from types import SimpleNamespace
        from pipeline.unity import open_in_unity

        export = self.root / "export"
        export.mkdir()
        model = export / "mesh.glb"
        model.write_bytes(DUMMY_GLB_BYTES)
        script = self.root / "Assets/Scripts/SpatialViewerBuild.cs"
        script.parent.mkdir(parents=True)
        script.touch()
        player = self.root / "Build/SpatialViewer.exe"

        def build(cmd, **kwargs):
            self.assertIn("-batchmode", cmd)
            self.assertIn("SpatialViewer.Editor.SpatialViewerBuild.BuildWindows", cmd)
            self.assertEqual(kwargs["creationflags"], subprocess.CREATE_NO_WINDOW)
            data = player.parent / "SpatialViewer_Data"
            data.mkdir(parents=True, exist_ok=True)
            (data / "globalgamemanagers").touch()
            player.touch()
            player.with_suffix(".built").touch()
            return SimpleNamespace(returncode=0)

        def launch():
            return open_in_unity([SimpleNamespace(glb_path=model)], export_dir=export,
                                 project_path=self.root, wait_for_load=False, launch_gestures=False)

        with patch("pipeline.unity.find_unity_editor", return_value="Unity.exe"), patch(
            "pipeline.unity.subprocess.run", side_effect=build
        ) as builds, patch("pipeline.unity.subprocess.Popen") as spawn, patch(
            "pipeline.unity._player_running", side_effect=[False, False, True]
        ):
            launch()
            self.assertEqual(spawn.call_args.args[0],
                             [str(player), "-screen-fullscreen", "1", "-window-mode", "borderless"])
            self.assertTrue(json.loads((export / ".open_request").read_text())["standalone"])
            launch()
            self.assertEqual(builds.call_count, 1)
            self.assertIsNone(launch()["unity_proc"])
            self.assertEqual(spawn.call_count, 2)

    def test_open_in_unity_stages_glb_and_launches_unity_and_gestures(self) -> None:
        from types import SimpleNamespace
        from pipeline.unity import open_in_unity

        src_dir = self.root / "glb_src"
        src_dir.mkdir()
        glb_file = src_dir / "mesh.glb"
        glb_file.write_bytes(DUMMY_GLB_BYTES)
        os.utime(glb_file, (1_600_000_000, 1_600_000_000))
        res = Trellis2Result(name="saturo hero", glb_path=glb_file, input_path=self.root / "saturo.png")

        export_dir = self.root / "unity_export"
        unity_exe = self.root / "Unity.exe"
        unity_exe.write_bytes(b"exe")
        project_dir = self.root / "UnityProject"
        project_dir.mkdir()

        popen_calls = []
        marker_written_before_gesture = {"ok": False}

        def fake_popen(cmd, **kwargs):
            popen_calls.append((cmd, kwargs))
            if cmd[0] == str(unity_exe):
                # Simulate Unity opening the scene and finishing GLB load asynchronously
                def _write_marker() -> None:
                    time.sleep(0.05)
                    (export_dir / ".model_loaded").write_text(
                        json.dumps({**json.loads((export_dir / ".open_request").read_text()), "udp_port": 55012, "loaded_at": time.time()}),
                        encoding="utf-8",
                    )

                import threading
                threading.Thread(target=_write_marker, daemon=True).start()
            elif cmd[1].endswith("hand_gesture_bridge.py"):
                marker_written_before_gesture["ok"] = (export_dir / ".model_loaded").is_file()
                (export_dir / ".gesture_bridge.pid").write_text("1002")
            return SimpleNamespace(pid=1000 + len(popen_calls))

        # Case 1: Unity closed -> stages GLB, writes .open_request, waits for Unity .model_loaded, then launches gesture bridge
        with patch("pipeline.unity._is_unity_project_open", return_value=False), patch(
            "pipeline.unity.find_unity_editor", return_value=unity_exe
        ), patch("pipeline.unity.subprocess.Popen", side_effect=fake_popen):
            out = open_in_unity(
                [res],
                project_path=project_dir,
                export_dir=export_dir,
                launch_gestures=True,
                wait_for_load=True,
                load_timeout=5.0,
            )

        staged_glb = export_dir / "saturo_hero.glb"
        self.assertEqual(out["staged"], [staged_glb])
        self.assertEqual(staged_glb.read_bytes(), DUMMY_GLB_BYTES)
        self.assertGreater(staged_glb.stat().st_mtime, 1_700_000_000)
        self.assertTrue((export_dir / ".open_request").is_file())
        self.assertTrue(out["model_loaded"])
        self.assertTrue(marker_written_before_gesture["ok"])
        self.assertEqual(len(popen_calls), 2)
        unity_cmd = popen_calls[0][0]
        self.assertEqual(unity_cmd[0], str(unity_exe))
        self.assertIn("-projectPath", unity_cmd)
        self.assertIn("SpatialViewer.Editor.SpatialViewerAutoPlay.OpenAndPlay", unity_cmd)
        gesture_cmd, gesture_kwargs = popen_calls[1]
        self.assertTrue(gesture_cmd[1].endswith("hand_gesture_bridge.py"))
        self.assertEqual(gesture_cmd[gesture_cmd.index("--port") + 1], "55012")
        self.assertIn("--follow-unity", gesture_cmd)
        self.assertIn("--no-preview", gesture_cmd)
        self.assertEqual(gesture_kwargs["stdin"], subprocess.DEVNULL)
        self.assertIn(str(export_dir.resolve()), gesture_cmd)
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            self.assertEqual(gesture_kwargs.get("creationflags"), subprocess.CREATE_NO_WINDOW)

        # Case 2: Unity already open + gesture PID already running -> hot-load only, no duplicate processes
        (export_dir / ".gesture_bridge.pid").write_text("4242", encoding="utf-8")
        (export_dir / ".model_loaded").write_text(
            json.dumps({"glb": str(staged_glb), "loaded_at": time.time() + 1.0}),
            encoding="utf-8",
        )
        def confirm(*args, **kwargs):
            (export_dir / ".model_loaded").write_text((export_dir / ".open_request").read_text())
            return json.loads((export_dir / ".model_loaded").read_text())

        popen_calls.clear()
        with patch("pipeline.unity._wait_for_unity_model_loaded", side_effect=confirm), patch("pipeline.unity._is_unity_project_open", return_value=True), patch(
            "pipeline.unity._is_pid_running", return_value=True
        ), patch("pipeline.unity.subprocess.Popen", side_effect=fake_popen):
            out2 = open_in_unity(
                [res],
                project_path=project_dir,
                export_dir=export_dir,
                launch_gestures=True,
                wait_for_load=True,
                load_timeout=0.05,
            )

        self.assertIsNone(out2["unity_proc"])
        self.assertIsNone(out2["gesture_proc"])
        self.assertEqual(popen_calls, [])

    def test_stale_or_wrong_glb_cannot_start_bridge(self):
        from pipeline.unity import open_in_unity, _wait_for_unity_model_loaded

        source = self.root / "mesh.glb"
        source.write_bytes(DUMMY_GLB_BYTES)
        export = self.root / "export"
        export.mkdir()
        marker = export / ".model_loaded"
        marker.write_text(json.dumps({"glb": str(source), "request_id": "current"}))
        self.assertFalse(_wait_for_unity_model_loaded(export, export / source.name, "current", 0))
        marker.write_text(json.dumps({"glb": str(export / source.name), "request_id": "previous"}))
        result = Trellis2Result(name="mesh", glb_path=source, input_path=self.root / "photo.png")
        with patch("pipeline.unity._is_unity_project_open", return_value=True), patch(
            "pipeline.unity.start_gesture_bridge"
        ) as start:
            for gestures in (False, True):
                with self.assertRaises(TimeoutError):
                    open_in_unity([result], project_path=self.root, export_dir=export,
                                  launch_gestures=gestures, wait_for_load=True, load_timeout=0)
            start.assert_not_called()

        (export / ".model_failed").write_text(json.dumps({
            "glb": str(export / source.name), "request_id": "current", "error": "Import failed"
        }))
        with self.assertRaisesRegex(RuntimeError, "Import failed"):
            _wait_for_unity_model_loaded(export, export / source.name, "current", 0)

    def test_bridge_startup_failure_is_reported(self):
        from pipeline.unity import start_gesture_bridge

        with patch("pipeline.unity.subprocess.Popen") as spawn:
            spawn.return_value.poll.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "gesture_bridge.log"):
                start_gesture_bridge(self.root, no_preview=True)
            self.assertIn("--no-preview", spawn.call_args.args[0])

    def test_read_loaded_model_name_parses_marker(self) -> None:
        from hand_gesture_bridge import _read_loaded_model_name

        export_dir = self.root / "unity_export_marker"
        export_dir.mkdir()
        self.assertIsNone(_read_loaded_model_name(export_dir))

        (export_dir / ".model_loaded").write_text(
            json.dumps({"glb": r"D:\GraduationProject\unity_export\batman.glb", "loaded_at": 1795470020.049}),
            encoding="utf-8",
        )
        self.assertEqual(_read_loaded_model_name(export_dir), "batman.glb")

    def test_trellis2_mcp_does_not_import_torch_and_registers_tools(self) -> None:
        code = (
            "import json, sys; "
            "import trellis2_mcp; "
            "assert 'torch' not in sys.modules, 'torch unexpectedly imported'; "
            "names = sorted(t.name for t in trellis2_mcp.mcp._tool_manager.list_tools()); "
            "print(json.dumps(names))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        tools = json.loads(proc.stdout.strip())
        self.assertEqual(tools, ["trellis2_generate", "trellis2_health"])

    def test_health_sends_bearer_token(self) -> None:
        captured_headers: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured_headers.update(dict(request.headers))
            return httpx.Response(200, json={"status": "ready"})

        with httpx.Client(transport=httpx.MockTransport(handler)) as mock_client:
            reconstructor = Trellis2RemoteReconstructor(
                Trellis2Settings(enhance_2d=False, endpoint_id="testendpoint123", api_key="rpa_test_key"),
                http_client=mock_client, volume_store=Mock(),
            )
            payload = reconstructor.health()

        self.assertEqual(payload, {"status": "ready"})
        self.assertEqual(captured_headers.get("authorization"), "Bearer rpa_test_key")

    def test_start_sh_uses_lf_and_prefers_runpod_volume(self) -> None:
        raw = (PROJECT_ROOT / "runpod" / "start.sh").read_bytes()
        self.assertNotIn(b"\r", raw)
        text = raw.decode("utf-8")
        self.assertIn("/runpod-volume", text)
        self.assertNotIn("/workspace", text)
        self.assertIn("exec python /app/queue_handler.py", text)
        self.assertNotIn("exec uvicorn", text)
        self.assertIn("TRITON_CACHE_DIR", text)
        self.assertIn("FLEX_GEMM_AUTOTUNE_CACHE_PATH", text)


if __name__ == "__main__":
    unittest.main()
