"""Configuration for Spatiala image preparation, RunPod generation and Unity."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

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

    pod_url: str = ""               # defaults to TRELLIS2_POD_URL env var
    api_key: str | None = None      # defaults to TRELLIS2_API_KEY env var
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
    timeout_seconds: float = 1200.0
