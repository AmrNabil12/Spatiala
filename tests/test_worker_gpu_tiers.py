import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient

from runpod.server import GenerationParams, Trellis2Engine, create_app


class WorkerGpuTierTests(unittest.TestCase):
    def test_nominal_gpu_capacity(self):
        engine = Trellis2Engine()
        for name, capacity in (("NVIDIA L40", 47.5), ("NVIDIA RTX 6000 Ada Generation", 47.5)):
            engine.gpu_name, engine.vram_gb = name, capacity
            engine.validate_pipeline_gpu("1536_cascade")
            with self.assertRaisesRegex(ValueError, "24 GB GPU"):
                engine.validate_pipeline_gpu("512")
        engine.gpu_name, engine.vram_gb = "NVIDIA GeForce RTX 4090", 23.52
        for pipeline_type in ("512", "1024", "1024_cascade"):
            engine.validate_pipeline_gpu(pipeline_type)
        for capacity in (23.52, 31.36, 79.5, 95.5):
            engine.vram_gb = capacity
            with self.assertRaisesRegex(ValueError, "48 GB GPU"):
                engine.validate_pipeline_gpu("1536_cascade")

    def test_configured_tier_rejects_mismatched_device(self):
        from unittest.mock import patch
        from runpod.gpu_policy import validate_device
        with patch.dict("os.environ", {"SPATIALA_GPU_TIER": "24"}):
            with self.assertRaisesRegex(ValueError, "24 GB GPU"):
                validate_device("NVIDIA L40", 48 * 1024**3)

    def test_wrong_gpu_rejected_at_submission_and_before_inference(self):
        engine = Trellis2Engine()
        engine.status = "ready"
        engine.vram_gb = 23.52
        engine._pipeline = object()
        engine._run_once = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            jobs = Path(tmp)
            with TestClient(create_app(engine, jobs, api_key="", autoload=False)) as client:
                for path in ("/jobs", "/generate"):
                    response = client.post(
                        path,
                        data={"pipeline_type": "1536_cascade"},
                        files={"image": ("unused.png", b"unused", "image/png")},
                    )
                    self.assertEqual(response.status_code, 422, response.text)
                    self.assertIn("48 GB GPU", response.json()["detail"])
            with self.assertRaisesRegex(ValueError, "48 GB GPU"):
                engine.generate_glb(None, GenerationParams(pipeline_type="1536_cascade"), jobs / "mesh.glb")
        engine._run_once.assert_not_called()


    def test_reference_gpu_requires_explicit_opt_in_and_high_route(self):
        from unittest.mock import patch
        from runpod.gpu_policy import validate_device, required_tier
        name = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
        total = 95 * 1024**3
        with patch.dict("os.environ", {"SPATIALA_GPU_TIER":"96",
                                      "SPATIALA_REFERENCE_VALIDATION":"0"}):
            with self.assertRaises(ValueError):
                validate_device(name,total,pipeline_type="1536_cascade")
        with patch.dict("os.environ", {"SPATIALA_GPU_TIER":"96",
                                      "SPATIALA_REFERENCE_VALIDATION":"1"}):
            policy = validate_device(name,total,pipeline_type="1536_cascade")
            self.assertTrue(policy["reference_validation"])
            self.assertEqual(policy["budget_bytes"],total)
            self.assertEqual(policy["tier"],96)
            self.assertEqual(required_tier("1536_cascade"),48)
            with self.assertRaises(ValueError):
                validate_device(name,total,pipeline_type="1024_cascade")
            with self.assertRaises(ValueError):
                validate_device("Ada",48 * 1024**3,pipeline_type="1536_cascade")
            with self.assertRaises(ValueError):
                validate_device(name,total,count=2)
        with patch.dict("os.environ", {"SPATIALA_GPU_TIER":"48",
                                      "SPATIALA_REFERENCE_VALIDATION":"1"}):
            with self.assertRaises(ValueError):
                validate_device(name,total)
