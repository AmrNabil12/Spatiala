"""CPU end-to-end queue/S3 contract and worker integrity tests, without a GPU or credentials."""
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

import httpx
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
from PIL import Image

from pipeline.config import Trellis2Settings
from pipeline.job_protocol import fingerprint, sha256_file
from pipeline.trellis2_client import Trellis2RemoteReconstructor
from pipeline.volume_store import VolumeStore
from runpod.artifact_store import ArtifactStore
from runpod.queue_handler import QueueWorker

GLB = struct.pack("<4sII", b"glTF", 2, 24) + struct.pack("<I4s", 4, b"JSON") + b"{}  "


class DiskS3:
    """Expose the same mounted files through an S3-shaped client."""
    def __init__(self, root):
        self.root = root
    def put_object(self, *, Bucket, Key, Body):
        dest = self.root / Key
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(Body.read())
    def get_object(self, *, Bucket, Key):
        path = self.root / Key
        if not path.exists():
            raise ClientError({"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}}, "GetObject")
        raw = path.read_bytes()
        return {"Body": StreamingBody(io.BytesIO(raw), len(raw))}


class QueueExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mount = self.root / "volume"
        self.mount.mkdir()
        self.image = self.root / "input.png"
        Image.new("RGB", (4, 4), "red").save(self.image)
        self.settings = Trellis2Settings(endpoint_id="testendpoint123", api_key="test-key", enhance_2d=False,
                                         pipeline_type="1536_cascade", poll_interval=0.01)
        self.store = ArtifactStore(self.mount, require_mount=False, quota_bytes=10 * 1024**3)
        self.volume = VolumeStore(self.settings, client=DiskS3(self.mount))
        self.engine = Mock(status="ready")
        def generate(image, params, path, *, on_stage, profile_dir, on_metadata):
            self.assertEqual(params.pipeline_type, "1536_cascade")
            on_stage("exporting_glb")
            on_metadata({"decoded_resolution": 1408})
            path.write_bytes(GLB)
            profile = profile_dir / ("profile-" + "c"*32)
            profile.mkdir()
            (profile / "events.jsonl").write_text("{}\n")
        self.engine.generate_glb.side_effect = generate
        self.worker = QueueWorker(store=self.store, engine=self.engine)

    def test_generation_publishes_manifest_and_resume_never_contacts_worker(self):
        requests = []
        events = []
        def handler(request):
            requests.append(request.url.path)
            self.assertTrue(request.url.path.endswith("/run"))
            event = json.loads(request.content)
            events.append(event)
            with patch.dict(os.environ, {"SPATIALA_QUALIFIED_PIPELINES": "1536_cascade"}):
                result = self.worker(event)
                self.assertEqual(result["decoded_resolution"], 1408)
                self.assertEqual(self.worker(event), result)
            return httpx.Response(200, json={"id": "test-queue-id", "status": "COMPLETED"})
        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            reconstructor = Trellis2RemoteReconstructor(self.settings, http_client=http, volume_store=self.volume)
            result = reconstructor.reconstruct(self.image, self.root / "output")
            self.assertEqual(result.glb_path.read_bytes(), GLB)
            result.glb_path.unlink()
            reconstructor.resume(result.glb_path.parent / "job-receipt.json")
            self.assertEqual(result.glb_path.read_bytes(), GLB)
        self.assertEqual(len(requests), 1)
        self.engine.generate_glb.assert_called_once()

    def test_route_execution_timeout(self):
        from dataclasses import replace
        from pipeline.runpod_queue_client import RunpodQueueClient
        client = RunpodQueueClient(self.settings, self.volume)
        with patch.dict(os.environ, {"SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS": "3600",
                                     "SPATIALA_RUNPOD_EXECUTION_TIMEOUT_SECONDS": "1800"}):
            self.assertEqual(client.execution_timeout_ms(), 3600000)
            standard = RunpodQueueClient(replace(self.settings, pipeline_type="1024_cascade"), self.volume)
            self.assertEqual(standard.execution_timeout_ms(), 1800000)
            four_k = RunpodQueueClient(replace(self.settings, pipeline_type='1024_cascade', texture_size=4096), self.volume)
            self.assertEqual(four_k.execution_timeout_ms(), 3600000)
        receipt_path = self.root / "invalid.json"
        with patch.dict(os.environ, {"SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS": "3601"}):
            with self.assertRaisesRegex(ValueError, "60 to 3600"):
                client.submit(self.image, {}, receipt_path, "test", self.image)
        self.assertFalse(receipt_path.exists())

    def test_4096_cli_routes_stages_named_model_and_opens_unity(self):
        import generate
        from types import SimpleNamespace
        self.image = self.root / 'knight photo.png'
        Image.new('RGB', (4, 4), 'red').save(self.image)
        requested = []
        def generate_mesh(image, params, path, **kwargs):
            requested.append((params.pipeline_type, params.texture_size))
            kwargs['on_metadata']({'decoded_resolution': 1024})
            path.write_bytes(GLB)
        self.engine.generate_glb.side_effect = generate_mesh
        calls = []
        def handler(request):
            calls.append(str(request.url))
            self.assertEqual(request.headers['Authorization'], 'Bearer high-key')
            self.worker(json.loads(request.content))
            return httpx.Response(200, json={'id': 'queue-id', 'status': 'COMPLETED'})
        env = {'SPATIALA_QUALIFIED_PIPELINES': '1024_cascade',
               'SPATIALA_RUNPOD_ENDPOINT_ID': 'standard123',
               'SPATIALA_RUNPOD_1536_ENDPOINT_ID': 'highres123',
               'SPATIALA_RUNPOD_1536_API_KEY': 'high-key'}
        export = self.root / 'unity_export'
        with patch.dict(os.environ, env, clear=True), httpx.Client(transport=httpx.MockTransport(handler)) as http:
            reconstructor = Trellis2RemoteReconstructor(
                Trellis2Settings(pipeline_type='1024_cascade', texture_size=4096, enhance_2d=False),
                http_client=http, volume_store=self.volume)
            with patch('sys.argv', ['generate.py', str(self.image), '--pipeline-type', '1024_cascade',
                       '--trellis-texture-size', '4096', '--no-enhance-2d', '--no-gestures', '--unity-project', str(self.root),
                       '--output-dir', str(self.root / 'output')]), \
                 patch('pipeline.trellis2_client.Trellis2RemoteReconstructor', return_value=reconstructor), \
                 patch.object(generate, 'UNITY_EXPORT_DIR', export), \
                 patch('pipeline.unity._is_unity_project_open', return_value=False), \
                 patch('pipeline.unity.find_unity_editor', return_value=Path('Unity.exe')), \
                 patch('pipeline.unity.subprocess.Popen', return_value=SimpleNamespace(pid=123)) as launch:
                self.assertEqual(generate.main(), 0)
            target = export / 'knight_photo_1024_cascade_4096.glb'
            self.assertEqual(target.read_bytes(), GLB)
            self.assertEqual(Path(json.loads((export / '.open_request').read_text())['glb']), target)
            launch.assert_called_once()
            self.assertIn('SpatialViewer.Editor.SpatialViewerAutoPlay.OpenAndPlay', launch.call_args.args[0])
            receipt = next((self.root / 'output').rglob('job-receipt.json'))
            # Resume with unrelated CLI defaults still uses the original texture, route and filename.
            resumed = Trellis2RemoteReconstructor(Trellis2Settings(enhance_2d=False),
                                                 http_client=http, volume_store=self.volume).resume(receipt)
            self.assertEqual(resumed.name, target.stem)
        self.assertEqual(calls, ['https://api.runpod.ai/v2/highres123/run'])
        self.assertEqual(requested, [('1024_cascade', 4096)])

    def test_ambiguous_submission_is_not_retried(self):
        calls = []
        def handler(request):
            calls.append(request)
            raise httpx.ReadTimeout("response lost", request=request)
        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            reconstructor = Trellis2RemoteReconstructor(self.settings, http_client=http, volume_store=self.volume)
            with self.assertRaisesRegex(RuntimeError, "outcome uncertain"):
                reconstructor.reconstruct(self.image, self.root / "output")
            receipt = self.root / "output/job-receipt.json"
            self.assertEqual(json.loads(receipt.read_text())["state"], "SUBMISSION_UNKNOWN")
            with self.assertRaisesRegex(RuntimeError, "uncertain"):
                reconstructor.resume(receipt)
        self.assertEqual(len(calls), 1)

    def test_unqualified_pipeline_never_loads_model(self):
        from runpod.server import GenerationParams
        job = "a"*32
        self.store.job(job).mkdir(parents=True)
        source = self.store.job(job) / "input.png"
        source.write_bytes(self.image.read_bytes())
        event = {"input": {"schema_version": 1, "client_job_id": job,
                          "input_sha256": sha256_file(source),
                          "params": GenerationParams(pipeline_type="1536_cascade").model_dump()}}
        with patch.dict(os.environ, {"SPATIALA_QUALIFIED_PIPELINES": "512"}):
            with self.assertRaisesRegex(ValueError, "not qualified"):
                self.worker(event)
        self.engine.generate_glb.assert_not_called()
        self.assertFalse((self.store.job(job) / "manifest.json").exists())

    def test_corrupt_download_does_not_replace_existing_file(self):
        key = "test/mesh.glb"
        self.volume.upload(key, self.image)
        dest = self.root / "mesh.glb"
        dest.write_bytes(GLB)
        with patch("pipeline.volume_store.time.sleep"):
            with self.assertRaises(ValueError):
                self.volume.download({"key": key, "bytes": len(GLB), "sha256": "0"*64}, dest)
        self.assertEqual(dest.read_bytes(), GLB)
        self.assertEqual(list(self.root.glob("*.part")), [])
