"""Separate 24 GB and 48 GB queues; validate before model loading and inference."""
import os

DEVICE_BUDGET_BYTES = 45_000_000_000
STANDARD_BUDGET_BYTES = 23_000_000_000
PIPELINE_TIERS = {"512": 24, "1024": 24, "1024_cascade": 24, "1536_cascade": 48}


def required_tier(pipeline_type):
    try:
        return PIPELINE_TIERS[pipeline_type]
    except KeyError:
        raise ValueError(f"Unknown pipeline: {pipeline_type}") from None


def validate_device(name, total_bytes, count=1, pipeline_type=None):
    if 22 * 1024**3 <= total_bytes <= 25 * 1024**3:
        tier = 24
    elif 44 * 1024**3 <= total_bytes <= 49 * 1024**3:
        tier = 48
    else:
        tier = None
    configured = os.getenv("SPATIALA_GPU_TIER", "").strip()
    if configured not in ("", "24", "48"):
        raise ValueError("SPATIALA_GPU_TIER must be 24 or 48")
    expected = required_tier(pipeline_type) if pipeline_type is not None else (int(configured) if configured else None)
    if count != 1 or not name or tier is None or (expected is not None and tier != expected):
        wanted = f"{expected} GB GPU" if expected else "24 GB or 48 GB GPU"
        raise ValueError(f"Requires one {wanted}; found {name}, {total_bytes} bytes, count={count}")
    if configured and tier != int(configured):
        raise ValueError(f"Worker configured for {configured} GB GPU but detected {tier} GB GPU")
    budget = DEVICE_BUDGET_BYTES if tier == 48 else min(STANDARD_BUDGET_BYTES, total_bytes - 512 * 1024**2)
    return {"name": name, "total_bytes": total_bytes, "tier": tier, "budget_bytes": budget}


def validate_cuda(torch, pipeline_type=None):
    if not torch.cuda.is_available():
        raise ValueError("CUDA is required on the queue worker")
    properties = torch.cuda.get_device_properties(0)
    return validate_device(properties.name, properties.total_memory, torch.cuda.device_count(), pipeline_type)
