"""Configuration for Spatiala image preparation, RunPod generation and Unity."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv
from .job_protocol import requires_high_capacity

PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")
OUTPUT_DIR = PROJECT_DIR / "output"
UNITY_EXPORT_DIR = PROJECT_DIR / "unity_export"
DEFAULT_UNITY_PROJECT = Path(os.environ.get("UNITY_PROJECT_PATH") or PROJECT_DIR / "UnityViewer")


def safe_name(text: str) -> str:
    """Sanitize a filename stem into a safe model/folder identifier."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_") or "model"


@dataclass(frozen=True)
class Trellis2Settings:
    """Tunable parameters for remote TRELLIS.2 generation on RunPod."""

    endpoint_id: str = ''  # explicit override only
    api_key: str | None = None  # explicit override only
    s3_profile: str = field(default_factory=lambda: os.getenv('SPATIALA_S3_PROFILE', 'runpod'))
    s3_bucket: str = field(default_factory=lambda: os.getenv('SPATIALA_S3_BUCKET', 'gc15c7eo5n'))
    s3_region: str = field(default_factory=lambda: os.getenv('SPATIALA_S3_REGION', 'eu-ro-1'))
    s3_endpoint: str = field(default_factory=lambda: os.getenv('SPATIALA_S3_ENDPOINT', 'https://s3api-eu-ro-1.runpod.io'))
    pipeline_type: str = "1024_cascade"
    seed: int = 42
    decimation_target: int = 300_000
    texture_size: int = 2048
    remesh: bool = True
    remesh_band: float = 1.0
    remesh_project: float = 0.0
    preprocess_image: bool = True
    extension_webp: bool = False
    enhance_2d: bool = True
    gemini_api_key: str | None = None
    gemini_model: str = field(default_factory=lambda: os.environ.get("GEMINI_IMAGE_MODEL", "gemini-nano-banana-2.1"))
    poll_interval: float = 5.0
    timeout_seconds: float = 3600.0


def resolve_queue(settings: Trellis2Settings, pipeline_type: str | None = None,
                  texture_size: int | None = None) -> Trellis2Settings:
    """Resolve the route at submission (or from a receipt on resume), never by fallback."""
    pipeline = pipeline_type or settings.pipeline_type
    if pipeline not in ("512", "1024", "1024_cascade", "1536_cascade"):
        raise ValueError(f"Unknown pipeline: {pipeline}")
    texture = settings.texture_size if texture_size is None else texture_size
    high = requires_high_capacity(pipeline, texture)
    endpoint_var = "SPATIALA_RUNPOD_1536_ENDPOINT_ID" if high else "SPATIALA_RUNPOD_ENDPOINT_ID"
    key_var = "SPATIALA_RUNPOD_1536_API_KEY" if high else "SPATIALA_RUNPOD_API_KEY"
    endpoint = settings.endpoint_id.strip() or os.getenv(endpoint_var, "").strip()
    if settings.api_key is not None:
        key = settings.api_key
    else:
        key = os.getenv(key_var) or os.getenv("RUNPOD_API_KEY")
    return replace(settings, pipeline_type=pipeline, texture_size=texture, endpoint_id=endpoint, api_key=key)
