import base64
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from PIL import Image

from pipeline.config import Trellis2Settings
from pipeline.image_prep import enhance_image_for_3d
from pipeline.trellis2_client import Trellis2RemoteReconstructor


def png_bytes(size=(73, 41), color="white"):
    stream = io.BytesIO()
    Image.new("RGB", size, color).save(stream, format="PNG")
    return stream.getvalue()


def provider_mock(payload):
    factory = MagicMock()
    factory.return_value.__enter__.return_value.interactions.create.return_value = (
        SimpleNamespace(output_image=SimpleNamespace(data=base64.b64encode(payload).decode("ascii")))
    )
    return factory


class ImagePreparationTests(unittest.TestCase):
    def test_missing_key_fails_before_provider_call(self):
        with patch.dict(os.environ, {}, clear=True), patch("google.genai.Client") as factory:
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                enhance_image_for_3d("unused.png", "unused-enhanced.png")
            factory.assert_not_called()

    def test_native_output_size_and_model_are_preserved(self):
        factory = provider_mock(png_bytes(size=(137, 83), color="blue"))
        with tempfile.TemporaryDirectory() as folder, patch("google.genai.Client", factory):
            source = Path(folder) / "input.jpg"
            Image.new("RGB", (30, 20), "red").save(source)
            destination = Path(folder) / "result.png"
            result = enhance_image_for_3d(source, destination, api_key="test-key", model="test-image-model")
            with Image.open(result) as output:
                self.assertEqual(output.size, (137, 83))
                self.assertEqual(output.getpixel((0, 0)), (0, 0, 255))
            create = factory.return_value.__enter__.return_value.interactions.create
            self.assertEqual(create.call_args.kwargs["model"], "test-image-model")
            uploaded = create.call_args.kwargs["input"][1]
            self.assertEqual(uploaded["mime_type"], "image/png")
            with Image.open(io.BytesIO(base64.b64decode(uploaded["data"]))) as image:
                self.assertEqual(image.size, (30, 20))

    def test_no_image_response_does_not_write_a_file(self):
        factory = provider_mock(b"")
        factory.return_value.__enter__.return_value.interactions.create.return_value.output_image = None
        with tempfile.TemporaryDirectory() as folder, patch("google.genai.Client", factory):
            source = Path(folder) / "input.png"
            source.write_bytes(png_bytes())
            destination = Path(folder) / "result.png"
            with self.assertRaisesRegex(RuntimeError, "returned no image"):
                enhance_image_for_3d(source, destination, api_key="test-key")
            self.assertFalse(destination.exists())

    def test_invalid_provider_image_preserves_existing_result(self):
        factory = provider_mock(b"not an image")
        with tempfile.TemporaryDirectory() as folder, patch("google.genai.Client", factory):
            source = Path(folder) / "input.png"
            source.write_bytes(png_bytes())
            destination = Path(folder) / "result.png"
            destination.write_bytes(b"existing result")
            with self.assertRaises(OSError):
                enhance_image_for_3d(source, destination, api_key="test-key")
            self.assertEqual(destination.read_bytes(), b"existing result")
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ["input.png", "result.png"])

    def test_runpod_receives_enhanced_image_and_original_is_retained(self):
        original = png_bytes(color="red")
        enhanced = png_bytes(size=(90, 60), color="blue")
        factory = provider_mock(enhanced)
        volume = MagicMock()
        from pipeline.job_protocol import fingerprint
        def handler(request):
            import json
            body = json.loads(request.content)["input"]
            job = body["client_job_id"]
            attempt = "b" * 32
            volume.json.return_value = {
                "schema_version": 1, "status": "completed", "job_id": job,
                "attempt_id": attempt, "decoded_resolution": 1024,
                "request_fingerprint": fingerprint(body["input_sha256"], body["params"]),
                "artifact": {"key": f"queue-jobs/{job}/attempts/{attempt}/mesh.glb",
                             "bytes": 12, "sha256": "a" * 64},
            }
            return httpx.Response(200, json={"id": "queue-test", "status": "COMPLETED"})

        volume.download.side_effect = lambda artifact, dest: dest.write_bytes(b"test GLB")
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("google.genai.Client", factory),
            httpx.Client(transport=httpx.MockTransport(handler)) as http,
        ):
            source = Path(folder) / "photo.png"
            source.write_bytes(original)
            settings = Trellis2Settings(endpoint_id="testendpoint123", api_key="test-key", gemini_api_key="test-key")
            result = Trellis2RemoteReconstructor(settings, http_client=http, volume_store=volume).reconstruct(source, Path(folder) / "out")
            volume.upload.assert_called_once()
            self.assertEqual(volume.upload.call_args.args[1].read_bytes(), enhanced)
            self.assertEqual((Path(folder) / "out/input.png").read_bytes(), original)
            self.assertEqual(result.input_path.name, "input_enhanced.png")
            self.assertEqual(result.glb_path.read_bytes(), b"test GLB")

    def test_enhancement_failure_never_submits_raw_input(self):
        factory = provider_mock(b"")
        factory.return_value.__enter__.return_value.interactions.create.side_effect = RuntimeError("provider unavailable")
        http = MagicMock()
        with tempfile.TemporaryDirectory() as folder, patch("google.genai.Client", factory):
            source = Path(folder) / "photo.png"
            source.write_bytes(png_bytes())
            client = Trellis2RemoteReconstructor(
                Trellis2Settings(endpoint_id="testendpoint123", api_key="test-key", gemini_api_key="test-key"), http_client=http
            )
            with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
                client.reconstruct(source, Path(folder) / "out")
            http.request.assert_not_called()
