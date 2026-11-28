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
        posts = []

        def handler(request):
            if request.method == "POST":
                posts.append(request.content)
                return httpx.Response(202, json={"job_id": "abc123def456", "status": "queued"})
            if request.url.path.endswith("/glb"):
                return httpx.Response(200, content=b"test GLB")
            return httpx.Response(200, json={"status": "completed"})

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("google.genai.Client", factory),
            httpx.Client(transport=httpx.MockTransport(handler)) as http,
        ):
            source = Path(folder) / "photo.png"
            source.write_bytes(original)
            settings = Trellis2Settings(pod_url="https://worker.example", gemini_api_key="test-key")
            result = Trellis2RemoteReconstructor(settings, http_client=http).reconstruct(source, Path(folder) / "out")
            self.assertEqual(len(posts), 1)
            self.assertIn(enhanced, posts[0])
            self.assertNotIn(original, posts[0])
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
                Trellis2Settings(pod_url="https://worker.example", gemini_api_key="test-key"), http_client=http
            )
            with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
                client.reconstruct(source, Path(folder) / "out")
            http.post.assert_not_called()
