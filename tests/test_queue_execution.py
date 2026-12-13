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

    def test_cavity_submission_resume_and_evidence(self):
        from pipeline.runpod_queue_client import RunpodQueueClient
        from runpod.cavity_depth import Config, CavityTrace
        from tools import cavity_test1 as cli
        config = Config.model_validate_json((cli.ROOT/"runpod/motherboard.json").read_bytes())
        params = dict(pipeline_type="1536_cascade", seed=42, decimation_target=2000000, remesh=True,
                      remesh_band=1.0, remesh_project=0.0, preprocess_image=True, texture_size=2048,
                      extension_webp=False)
        local = self.root/"diagnostic"
        local.mkdir()
        receipt_path = local/"job-receipt.json"
        sha = sha256_file(self.image)
        requests = []

        def generate(image, params, path, *, on_stage, profile_dir, on_metadata, cavity):
            on_metadata({"decoded_resolution": 1536})
            trace = CavityTrace(profile_dir/("profile-"+"b"*32), raster=Mock(), **cavity)
            trace.save("events.jsonl", b"{}\n")
            trace.finish(["raw_dual_grid"])  # No fabricated success for a missing stage.
            path.write_bytes(GLB)
            (profile_dir/"device-memory.json").write_text(json.dumps(
                dict(peak_device_used_bytes=12345, observed_within_budget=True)))

        def handler(request):
            requests.append(request.method)
            body = json.loads(request.content)
            self.assertEqual(body["input"]["cavity"], config.model_dump())
            result = self.worker(body)
            self.assertFalse(result["cavity_complete"])
            self.assertEqual(result["cavity_config_sha256"], config.digest())
            self.assertEqual(result, self.worker(body))
            body["input"]["cavity"]["thresholds"][0] /= 2
            with self.assertRaisesRegex(ValueError, "different diagnostic"):
                self.worker(body)
            return httpx.Response(200, json={"id": "fixture", "status": "COMPLETED"})

        self.engine.generate_glb.side_effect = generate
        with patch.dict(os.environ, {"SPATIALA_CAVITY_TRACE": "1", "SPATIALA_QUALIFIED_PIPELINES": "1536_cascade",
                                     "SPATIALA_REVISION": "a"*40}), patch.object(cli, "INPUT", sha), \
                patch.object(cli, "OUT", local), httpx.Client(transport=httpx.MockTransport(handler)) as http:
            client = RunpodQueueClient(self.settings, self.volume, http)
            receipt = client.submit(self.image, params, receipt_path, "test", self.image, cavity=config)
            manifest = client.wait(receipt)
            job = self.store.job(receipt["client_job_id"])
            self.assertEqual((job/"input.png").read_bytes(), self.image.read_bytes())
            manifest["device_memory"] = dict(peak_device_used_bytes=12345, key=(
                f"queue-jobs/{receipt['client_job_id']}/attempts/{manifest['attempt_id']}/device-memory.json"))
            cli.retrieve(client, receipt, manifest, "a"*40, {})
            self.assertTrue((local/(manifest["attempt_id"]+".zip")).is_file())
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                client.completion(dict(receipt, cavity_config_sha256="f"*64))
            self.assertEqual(requests, ["POST"])
            self.engine.generate_glb.assert_called_once()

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
        receipt_path = self.root / "invalid.json"
        with patch.dict(os.environ, {"SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS": "3601"}):
            with self.assertRaisesRegex(ValueError, "60 to 3600"):
                client.submit(self.image, {}, receipt_path, "test", self.image)
        self.assertFalse(receipt_path.exists())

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
