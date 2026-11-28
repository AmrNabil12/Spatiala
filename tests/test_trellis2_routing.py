import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from pipeline.config import Trellis2Settings
from pipeline.trellis2_client import Trellis2RemoteReconstructor


class Trellis2RoutingTests(unittest.TestCase):
    def test_each_pipeline_defaults_to_its_own_endpoint_and_key(self):
        environment = {
            "TRELLIS2_POD_URL": "https://standard.example/",
            "TRELLIS2_API_KEY": "standard-key",
            "TRELLIS2_1536_POD_URL": "https://high-resolution.example/",
            "TRELLIS2_1536_API_KEY": "high-resolution-key",
        }
        with patch.dict(os.environ, environment, clear=True):
            for pipeline in ("512", "1024", "1024_cascade"):
                client = Trellis2RemoteReconstructor(Trellis2Settings(enhance_2d=False, pipeline_type=pipeline))
                self.assertEqual(client.pod_url, "https://standard.example")
                self.assertEqual(client._auth_headers(), {"Authorization": "Bearer standard-key"})

            client = Trellis2RemoteReconstructor(Trellis2Settings(enhance_2d=False, pipeline_type="1536_cascade"))
            self.assertEqual(client.pod_url, "https://high-resolution.example")
            self.assertEqual(client._auth_headers(), {"Authorization": "Bearer high-resolution-key"})

            override = Trellis2RemoteReconstructor(
                Trellis2Settings(enhance_2d=False, pipeline_type="1536_cascade", pod_url="https://other.example")
            )
            self.assertEqual(override.pod_url, "https://other.example")
            self.assertEqual(override._auth_headers(), {})

    def test_missing_1536_url_does_not_fall_back(self):
        with (
            patch.dict(os.environ, {"TRELLIS2_POD_URL": "https://standard.example"}, clear=True),
            patch("pipeline.trellis2_client._read_1536_setting", return_value=""),
            self.assertRaisesRegex(ValueError, "TRELLIS2_1536_POD_URL"),
        ):
            Trellis2RemoteReconstructor(Trellis2Settings(enhance_2d=False, pipeline_type="1536_cascade"))

    def test_submit_reuses_key_after_timeout_and_downloads_glb(self):
        submission_keys = []
        job_id = "abc123def456"

        def handler(request):
            if request.method == "POST":
                submission_keys.append(request.headers["Idempotency-Key"])
                if len(submission_keys) == 1:
                    raise httpx.ReadTimeout("response lost", request=request)
                return httpx.Response(202, json={"job_id": job_id, "status": "queued"})
            if request.url.path == f"/jobs/{job_id}":
                return httpx.Response(200, json={
                    "status": "completed",
                })
            return httpx.Response(200, content=b"test GLB")

        with tempfile.TemporaryDirectory() as tmp, httpx.Client(transport=httpx.MockTransport(handler)) as http:
            src = Path(tmp) / "input.png"
            src.write_bytes(b"test image")
            output = Path(tmp) / "result"
            client = Trellis2RemoteReconstructor(
                Trellis2Settings(enhance_2d=False, pod_url="https://standard.example"), http_client=http
            )
            with patch("pipeline.trellis2_client.time.sleep"):
                result = client.reconstruct(src, output)
            self.assertEqual(result.glb_path.read_bytes(), b"test GLB")
            self.assertEqual(len(submission_keys), 2)
            self.assertEqual(submission_keys[0], submission_keys[1])
