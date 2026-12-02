"""Prepare an input image for Spatiala's remote TRELLIS.2 generation."""
from __future__ import annotations

import base64
import io
import logging
import os
import uuid
from pathlib import Path

from PIL import Image, ImageOps

log = logging.getLogger(__name__)
DEFAULT_IMAGE_MODEL = "gemini-nano-banana-2.1"
PREPARATION_PROMPT = (
    "Prepare this subject as a clear, detailed reference image for single-image 3D reconstruction. "
    "Preserve its identity, colors, pose, proportions, visible parts, and fine details. "
    "Improve clarity and even illumination while retaining material boundaries. "
    "Keep the entire subject visible with a small margin, on a plain neutral background. "
    "Use one view and preserve the original composition."
)


def enhance_image_for_3d(
    image_path: str | Path,
    destination: str | Path,
    api_key: str | None = None,
    model: str = DEFAULT_IMAGE_MODEL,
) -> Path:
    """Save the provider's enhanced image at its native size as a PNG."""
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("Set GEMINI_API_KEY for image enhancement or pass --no-enhance-2d.")

    from google import genai

    with Image.open(image_path) as source:
        prepared = ImageOps.exif_transpose(source).convert("RGB")
        if os.getenv("SPATIALA_MEM_PROFILE") == "1":
            log.info("Gemini input size=%s oriented=%s mode=%s", source.size, prepared.size, prepared.mode)
        encoded = io.BytesIO()
        prepared.save(encoded, format="PNG")

    log.info("[%s] enhancing image with %s", Path(image_path).name, model)
    with genai.Client(api_key=key) as client:
        interaction = client.interactions.create(
            model=model,
            input=[
                {"type": "text", "text": PREPARATION_PROMPT},
                {"type": "image", "mime_type": "image/png",
                 "data": base64.b64encode(encoded.getvalue()).decode("ascii")},
            ],
        )

    image = interaction.output_image
    if image is None or not image.data:
        raise RuntimeError(f"Image enhancement with {model} returned no image.")
    payload = base64.b64decode(image.data, validate=True)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.{uuid.uuid4().hex}.png")
    try:
        with Image.open(io.BytesIO(payload)) as result:
            result.load()
            if os.getenv("SPATIALA_MEM_PROFILE") == "1":
                log.info("Gemini upload result size=%s mode=%s path=%s", result.size, result.mode, destination)
            result.save(temporary, format="PNG")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
