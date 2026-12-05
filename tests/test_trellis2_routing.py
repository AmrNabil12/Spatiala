import os
import unittest
from unittest.mock import Mock, patch

import httpx
from pipeline.config import Trellis2Settings
from pipeline.trellis2_client import Trellis2RemoteReconstructor


class Trellis2RoutingTests(unittest.TestCase):
    def test_all_pipelines_use_one_queue_and_key(self):
        environment = {"SPATIALA_RUNPOD_ENDPOINT_ID": "testendpoint123", "RUNPOD_API_KEY": "queue-key",
                       "TRELLIS2_POD_URL": "https://legacy.example",
                       "TRELLIS2_1536_POD_URL": "https://legacy-high.example"}
        def handler(request):
            self.assertEqual(str(request.url), "https://api.runpod.ai/v2/testendpoint123/health")
            self.assertEqual(request.headers["Authorization"], "Bearer queue-key")
            return httpx.Response(200, json={"jobs": {}})
        with patch.dict(os.environ, environment, clear=True), httpx.Client(transport=httpx.MockTransport(handler)) as http:
            for pipeline in ("512", "1024", "1024_cascade", "1536_cascade"):
                client = Trellis2RemoteReconstructor(Trellis2Settings(pipeline_type=pipeline),
                                                     http_client=http, volume_store=Mock())
                self.assertEqual(client.health(), {"jobs": {}})

    def test_missing_queue_config_does_not_fall_back(self):
        with patch.dict(os.environ, {"TRELLIS2_POD_URL": "https://legacy.example"}, clear=True):
            client = Trellis2RemoteReconstructor(Trellis2Settings(), volume_store=Mock())
            with self.assertRaisesRegex(ValueError, "SPATIALA_RUNPOD_ENDPOINT_ID"):
                client.health()
