import os
import unittest
from unittest.mock import Mock, patch

import httpx
from pipeline.config import Trellis2Settings, resolve_queue
from pipeline.trellis2_client import Trellis2RemoteReconstructor


class Trellis2RoutingTests(unittest.TestCase):
    def test_pipelines_route_to_correct_queue_and_key(self):
        env = {"SPATIALA_RUNPOD_ENDPOINT_ID": "standard123",
               "SPATIALA_RUNPOD_1536_ENDPOINT_ID": "highres123",
               "SPATIALA_RUNPOD_API_KEY": "standard-key",
               "SPATIALA_RUNPOD_1536_API_KEY": "high-key",
               "RUNPOD_API_KEY": "shared-key"}
        requests = []
        def handler(request):
            requests.append((str(request.url), request.headers["Authorization"]))
            return httpx.Response(200, json={"jobs": {}})
        with patch.dict(os.environ, env, clear=True), httpx.Client(transport=httpx.MockTransport(handler)) as http:
            for pipeline in ("512", "1024", "1024_cascade", "1536_cascade"):
                client = Trellis2RemoteReconstructor(Trellis2Settings(pipeline_type=pipeline),
                                                     http_client=http, volume_store=Mock())
                self.assertEqual(client.health(), {"jobs": {}})
        self.assertEqual(requests, [
            ("https://api.runpod.ai/v2/standard123/health", "Bearer standard-key")] * 3 +
            [("https://api.runpod.ai/v2/highres123/health", "Bearer high-key")])

    def test_missing_high_queue_does_not_fall_back(self):
        with patch.dict(os.environ, {"SPATIALA_RUNPOD_ENDPOINT_ID": "standard123",
                                    "RUNPOD_API_KEY": "shared"}, clear=True):
            client = Trellis2RemoteReconstructor(Trellis2Settings(pipeline_type="1536_cascade"),
                                                 volume_store=Mock())
            with self.assertRaisesRegex(ValueError, "SPATIALA_RUNPOD_1536_ENDPOINT_ID"):
                client.health()

    def test_missing_standard_queue_does_not_use_legacy_url(self):
        with patch.dict(os.environ, {"TRELLIS2_POD_URL": "https://legacy.example"}, clear=True):
            client = Trellis2RemoteReconstructor(Trellis2Settings(), volume_store=Mock())
            with self.assertRaisesRegex(ValueError, "SPATIALA_RUNPOD_ENDPOINT_ID"):
                client.health()

    def test_receipt_pipeline_selects_high_queue_even_with_default_cli_pipeline(self):
        with patch.dict(os.environ, {"SPATIALA_RUNPOD_ENDPOINT_ID": "standard123",
                                    "SPATIALA_RUNPOD_1536_ENDPOINT_ID": "highres123",
                                    "RUNPOD_API_KEY": "shared"}, clear=True):
            client = Trellis2RemoteReconstructor(Trellis2Settings(), volume_store=Mock())
            queue = client._queue("1536_cascade")
            self.assertEqual(queue.settings.endpoint_id, "highres123")
            self.assertEqual(queue.settings.api_key, "shared")
