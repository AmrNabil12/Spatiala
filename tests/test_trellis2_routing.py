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

    def test_4096_routes_every_pipeline_to_high_queue_without_changing_pipeline(self):
        env = {'SPATIALA_RUNPOD_ENDPOINT_ID': 'standard123',
               'SPATIALA_RUNPOD_1536_ENDPOINT_ID': 'highres123',
               'SPATIALA_RUNPOD_API_KEY': 'standard-key',
               'SPATIALA_RUNPOD_1536_API_KEY': 'high-key'}
        with patch.dict(os.environ, env, clear=True):
            for pipeline in ('512', '1024', '1024_cascade', '1536_cascade'):
                for texture in (2048, 4096):
                    with self.subTest(pipeline=pipeline, texture=texture):
                        resolved = resolve_queue(Trellis2Settings(pipeline_type=pipeline, texture_size=texture))
                        high = pipeline == '1536_cascade' or texture == 4096
                        self.assertEqual(resolved.endpoint_id, 'highres123' if high else 'standard123')
                        self.assertEqual(resolved.api_key, 'high-key' if high else 'standard-key')
                        self.assertEqual((resolved.pipeline_type, resolved.texture_size), (pipeline, texture))

    def test_4096_missing_high_endpoint_does_not_fall_back(self):
        with patch.dict(os.environ, {'SPATIALA_RUNPOD_ENDPOINT_ID': 'standard123',
                                    'RUNPOD_API_KEY': 'shared'}, clear=True):
            client = Trellis2RemoteReconstructor(Trellis2Settings(texture_size=4096), volume_store=Mock())
            with self.assertRaisesRegex(ValueError, 'SPATIALA_RUNPOD_1536_ENDPOINT_ID'):
                client.health()

    def test_explicit_override_is_preserved_for_4096(self):
        result = resolve_queue(Trellis2Settings(endpoint_id='override123', api_key='override-key',
                                               pipeline_type='1024_cascade', texture_size=4096))
        self.assertEqual((result.endpoint_id, result.api_key), ('override123', 'override-key'))
