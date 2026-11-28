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
from unittest.mock import patch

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


    def test_decode_uploaded_image_downscales_oversized_images(self) -> None:
        from runpod.server import MAX_INPUT_DIMENSION, _decode_uploaded_image

        buf = io.BytesIO()
        Image.new("RGB", (MAX_INPUT_DIMENSION * 2, MAX_INPUT_DIMENSION), (50, 100, 150)).save(
            buf, format="PNG"
        )
        decoded = _decode_uploaded_image(buf.getvalue())
        self.assertEqual(decoded.size, (MAX_INPUT_DIMENSION, MAX_INPUT_DIMENSION // 2))


class TestLocalClientAndIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_missing_pod_url_raises(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                Trellis2RemoteReconstructor(Trellis2Settings(enhance_2d=False, pod_url=""))

    def test_client_against_fastapi_app(self) -> None:
        engine = FakeEngine(status="ready")
        app = create_app(
            engine=engine,
            jobs_dir=self.root / "server_jobs",
            api_key="pod-secret",
            autoload=False,
        )
        img_path = self.root / "chair photo.png"
        img_path.write_bytes(_make_png_bytes())
        out_root = self.root / "output"

        with TestClient(app, base_url="http://testserver") as client:
            settings = Trellis2Settings(enhance_2d=False,
                pod_url="http://testserver",
                api_key="pod-secret",
                pipeline_type="1024",
                seed=7,
                poll_interval=0.01,
                timeout_seconds=10.0,
            )
            reconstructor = Trellis2RemoteReconstructor(settings, http_client=client)

            health = reconstructor.health()
            self.assertEqual(health["status"], "ready")

            results = reconstructor.reconstruct_many([img_path], output_root=out_root)
            self.assertEqual(len(results), 1)
            res = results[0]
            self.assertEqual(res.name, "chair_photo")
            self.assertTrue(res.glb_path.is_file())
            self.assertEqual(res.glb_path.read_bytes(), DUMMY_GLB_BYTES)
            self.assertTrue(res.input_path.is_file())
            self.assertEqual(res.input_path.read_bytes(), img_path.read_bytes())

        # Failure propagation when engine errors during generation
        fail_app = create_app(
            engine=FakeEngine(status="ready", fail_generation=True),
            jobs_dir=self.root / "fail_jobs",
            api_key="",
            autoload=False,
        )
        with TestClient(fail_app, base_url="http://testserver") as fail_client:
            reconstructor = Trellis2RemoteReconstructor(
                Trellis2Settings(enhance_2d=False, pod_url="http://testserver", poll_interval=0.01),
                http_client=fail_client,
            )
            with self.assertRaises(RuntimeError) as ctx:
                reconstructor.reconstruct(img_path, self.root / "fail_out")
            self.assertIn("Simulated CUDA OOM", str(ctx.exception))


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
                "--pod-url",
                "https://abc-8000.proxy.runpod.net",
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
            self.assertEqual(args.pod_url, "https://abc-8000.proxy.runpod.net")
            self.assertEqual(args.pipeline_type, "1536_cascade")
            self.assertEqual(args.seed, 99)
            self.assertEqual(args.decimation_target, 500_000)
            self.assertEqual(args.trellis_texture_size, 4096)
            self.assertTrue(args.no_remesh)
            self.assertTrue(args.no_unity)
            self.assertTrue(args.no_gestures)
            self.assertEqual(args.unity_project, Path(r"C:\Custom\UnityProject"))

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
                        json.dumps({"glb": str(export_dir / "saturo_hero.glb"), "loaded_at": time.time()}),
                        encoding="utf-8",
                    )

                import threading
                threading.Thread(target=_write_marker, daemon=True).start()
            elif cmd[1].endswith("hand_gesture_bridge.py"):
                marker_written_before_gesture["ok"] = (export_dir / ".model_loaded").is_file()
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
        if os.name == "nt" and hasattr(subprocess, "CREATE_NEW_CONSOLE"):
            self.assertEqual(gesture_kwargs.get("creationflags"), subprocess.CREATE_NEW_CONSOLE)

        # Case 2: Unity already open + gesture PID already running -> hot-load only, no duplicate processes
        (export_dir / ".gesture_bridge.pid").write_text("4242", encoding="utf-8")
        (export_dir / ".model_loaded").write_text(
            json.dumps({"glb": str(staged_glb), "loaded_at": time.time() + 1.0}),
            encoding="utf-8",
        )
        popen_calls.clear()
        with patch("pipeline.unity._is_unity_project_open", return_value=True), patch(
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
                Trellis2Settings(enhance_2d=False, pod_url="https://endpoint.api.runpod.ai", api_key="rpa_test_key"),
                http_client=mock_client,
            )
            payload = reconstructor.health()

        self.assertEqual(payload, {"status": "ready"})
        self.assertEqual(captured_headers.get("authorization"), "Bearer rpa_test_key")

    def test_client_retries_submit_on_timeout_and_503(self) -> None:
        img_path = self.root / "pc.png"
        img_path.write_bytes(_make_png_bytes())
        out_dir = self.root / "out_retry"

        submit_attempts = {"count": 0}
        poll_attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/jobs":
                submit_attempts["count"] += 1
                if submit_attempts["count"] == 1:
                    raise httpx.ReadTimeout("simulated gateway timeout", request=request)
                if submit_attempts["count"] == 2:
                    return httpx.Response(400, text="failed to assign worker")
                if submit_attempts["count"] == 3:
                    return httpx.Response(503, json={"detail": "TRELLIS.2 is still loading"})
                if submit_attempts["count"] == 4:
                    return httpx.Response(502, text="<!DOCTYPE html><html><body>502 Bad gateway</body></html>")
                return httpx.Response(
                    202,
                    json={
                        "job_id": "abc123def456",
                        "status": "loading_weights",
                        "stage": "downloading_or_loading_weights",
                    },
                )
            if request.method == "GET" and request.url.path == "/jobs/abc123def456":
                poll_attempts["count"] += 1
                if poll_attempts["count"] == 1:
                    return httpx.Response(502, text="<!DOCTYPE html><html><body>502 Bad gateway</body></html>")
                if poll_attempts["count"] == 2:
                    return httpx.Response(400, text="failed to assign worker")
                return httpx.Response(200, json={"job_id": "abc123def456", "status": "completed"})
            if request.method == "GET" and request.url.path == "/jobs/abc123def456/glb":
                return httpx.Response(200, content=DUMMY_GLB_BYTES)
            return httpx.Response(404)

        with patch("pipeline.trellis2_client.time.sleep", return_value=None):
            with httpx.Client(transport=httpx.MockTransport(handler)) as mock_client:
                reconstructor = Trellis2RemoteReconstructor(
                    Trellis2Settings(enhance_2d=False,
                        pod_url="https://endpoint.api.runpod.ai",
                        api_key="rpa_test_key",
                        poll_interval=0.1,
                        timeout_seconds=30.0,
                    ),
                    http_client=mock_client,
                )
                result = reconstructor.reconstruct(img_path, out_dir)

        self.assertEqual(submit_attempts["count"], 5)
        self.assertEqual(poll_attempts["count"], 3)
        self.assertEqual(result.glb_path.read_bytes(), DUMMY_GLB_BYTES)

        html_resp = httpx.Response(502, text="<!DOCTYPE html><html><body>Bad gateway</body></html>")
        with self.assertRaises(RuntimeError) as ctx:
            Trellis2RemoteReconstructor._raise_for_status(html_resp, "health check")
        self.assertNotIn("<html>", str(ctx.exception).lower())
        self.assertIn("HTML error page", str(ctx.exception))

    def test_start_sh_uses_lf_and_prefers_runpod_volume(self) -> None:
        raw = (PROJECT_ROOT / "runpod" / "start.sh").read_bytes()
        self.assertNotIn(b"\r", raw)
        text = raw.decode("utf-8")
        self.assertIn("/runpod-volume", text)
        self.assertIn("/workspace", text)
        self.assertLess(text.index("/runpod-volume"), text.index("/workspace"))
        self.assertIn("TRITON_CACHE_DIR", text)
        self.assertIn("FLEX_GEMM_AUTOTUNE_CACHE_PATH", text)


    def test_client_resets_deadline_for_cold_start_and_inference_phases(self) -> None:
        img_path = self.root / "cold.png"
        img_path.write_bytes(_make_png_bytes())
        out_dir = self.root / "out_cold"

        clock = {"now": 1000.0}
        submit_calls = {"n": 0}
        poll_calls = {"n": 0}

        def fake_monotonic() -> float:
            return clock["now"]

        def fake_sleep(dt: float) -> None:
            clock["now"] += dt

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/jobs":
                submit_calls["n"] += 1
                if submit_calls["n"] <= 2:
                    # Simulate 0.75s + 1.0s sleep + 0.75s = 2.5s of cold image pull (< 3.0s phase timeout)
                    clock["now"] += 0.75
                    raise httpx.ReadTimeout("worker booting", request=request)
                return httpx.Response(
                    202,
                    json={"job_id": "deadbeef1234", "status": "loading_weights", "stage": "downloading"},
                )
            if request.method == "GET" and request.url.path == "/jobs/deadbeef1234":
                poll_calls["n"] += 1
                if poll_calls["n"] <= 2:
                    # Simulate 2.4s of weight loading (cumulative > 4.9s > 3.0s single timeout!)
                    clock["now"] += 1.2
                    return httpx.Response(
                        200,
                        json={"job_id": "deadbeef1234", "status": "loading_weights", "stage": "moving_to_cuda"},
                    )
                if poll_calls["n"] <= 4:
                    # Simulate 2.4s of GPU inference (cumulative > 7.3s > 2x single timeout!)
                    clock["now"] += 1.2
                    return httpx.Response(
                        200,
                        json={"job_id": "deadbeef1234", "status": "running", "stage": "sampling_shape_hr"},
                    )
                return httpx.Response(200, json={"job_id": "deadbeef1234", "status": "completed"})
            if request.method == "GET" and request.url.path == "/jobs/deadbeef1234/glb":
                return httpx.Response(200, content=DUMMY_GLB_BYTES)
            return httpx.Response(404)

        with patch("pipeline.trellis2_client.time.monotonic", side_effect=fake_monotonic), patch(
            "pipeline.trellis2_client.time.sleep", side_effect=fake_sleep
        ):
            with httpx.Client(transport=httpx.MockTransport(handler)) as mock_client:
                reconstructor = Trellis2RemoteReconstructor(
                    Trellis2Settings(enhance_2d=False,
                        pod_url="https://endpoint.api.runpod.ai",
                        poll_interval=0.0,
                        timeout_seconds=3.0,
                    ),
                    http_client=mock_client,
                )
                result = reconstructor.reconstruct(img_path, out_dir)

        self.assertEqual(result.glb_path.read_bytes(), DUMMY_GLB_BYTES)
        self.assertGreater(clock["now"] - 1000.0, 6.5)


    def test_client_resets_stall_deadline_across_active_stage_transitions(self) -> None:
        from unittest.mock import patch as mock_patch

        img_path = self.root / "saturo_stage.png"
        Image.new("RGB", (16, 16), (90, 90, 90)).save(img_path)
        out_dir = self.root / "out_stage_progress"

        clock = {"now": 5000.0}
        stages = [
            ("running", "sampling_shape_hr"),
            ("running", "sampling_tex_hr"),
            ("running", "decoding_geometry"),
            ("running", "baking_textures"),
            ("running", "exporting_glb"),
            ("completed", "completed"),
        ]
        idx = {"i": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/jobs":
                return httpx.Response(202, json={"job_id": "a438abe0bd6c", "status": "running", "stage": "preprocessing_image"})
            if request.method == "GET" and request.url.path == "/jobs/a438abe0bd6c":
                # Each stage takes 4.0s, while timeout_seconds is 5.0s -> total 24s (4.8x timeout_seconds!)
                clock["now"] += 4.0
                st, sg = stages[min(idx["i"], len(stages) - 1)]
                idx["i"] += 1
                return httpx.Response(200, json={"job_id": "a438abe0bd6c", "status": st, "stage": sg})
            if request.method == "GET" and request.url.path == "/jobs/a438abe0bd6c/glb":
                return httpx.Response(200, content=DUMMY_GLB_BYTES)
            return httpx.Response(404)

        self.assertEqual(Trellis2Settings(enhance_2d=False).timeout_seconds, 1200.0)
        with httpx.Client(transport=httpx.MockTransport(handler), base_url="https://endpoint.api.runpod.ai") as mock_client:
            with mock_patch("pipeline.trellis2_client.time.monotonic", side_effect=lambda: clock["now"]):
                reconstructor = Trellis2RemoteReconstructor(
                    Trellis2Settings(enhance_2d=False,
                        pod_url="https://endpoint.api.runpod.ai",
                        poll_interval=0.0,
                        timeout_seconds=5.0,
                    ),
                    http_client=mock_client,
                )
                res = reconstructor.reconstruct(img_path, out_dir)
        self.assertEqual(res.glb_path.read_bytes(), DUMMY_GLB_BYTES)
        self.assertGreaterEqual(clock["now"] - 5000.0, 24.0)


if __name__ == "__main__":
    unittest.main()
