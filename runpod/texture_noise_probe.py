"""Diagnostic-only texture-noise substitution; original shape path is unchanged."""
from contextlib import contextmanager
from functools import wraps
import json
import os
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .geometry_fingerprint import fingerprint_value
else:
    from geometry_fingerprint import fingerprint_value

def sparse_fingerprint(value):
    return {"coords": fingerprint_value(value.coords), "feats": fingerprint_value(value.feats)}

def replacement_noise(noise, seed):
    import torch
    # Upstream creates its noise on CPU and transfers to the pipeline device.
    # A private CPU generator leaves the default RNG stream untouched.
    features = torch.randn(tuple(noise.feats.shape), dtype=noise.feats.dtype,
                           device="cpu", generator=torch.Generator(device="cpu").manual_seed(seed))
    return noise.replace(feats=features.to(noise.feats.device))

@contextmanager
def texture_attention(mode, report):
    """Use existing HR hybrid attention implementation, scoped to texture only."""
    if mode == "native":
        yield
        return
    if mode != "hybrid":
        raise ValueError("Unsupported texture attention mode")
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from trellis2.modules.attention import config as attention
    from trellis2.modules.sparse import config as sparse_config
    from trellis2.modules.sparse.attention import modules as sparse_attention_modules
    if __package__:
        from .server import _sparse_sdpa_math
    else:
        from server import _sparse_sdpa_math
    previous = attention.BACKEND, sparse_config.ATTN
    if previous != ("flash_attn", "flash_attn"):
        raise RuntimeError("Texture hybrid requires original dense/sparse FlashAttention settings")
    counts = report["attention_calls"]
    def observed(q, kv=None, v=None):
        counts["self" if kv is None else "cross"] += 1
        return _sparse_sdpa_math(q, kv, v, chunk_queries=True, efficient_self=True)
    attention.BACKEND = "sdpa"
    try:
        with patch.object(sparse_attention_modules, "sparse_scaled_dot_product_attention", observed), sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        attention.BACKEND, sparse_config.ATTN = previous

@contextmanager
def texture_noise_probe(directory, engine, params):
    setting = os.getenv("SPATIALA_TEXTURE_NOISE_SEED")
    mode = os.getenv("SPATIALA_TEXTURE_ATTN_MODE", "native")
    if mode not in ("native", "hybrid"):
        raise ValueError("SPATIALA_TEXTURE_ATTN_MODE must be native or hybrid")
    if not setting and mode == "native":
        yield
        return
    setting = setting or "original"
    if params.pipeline_type != "1536_cascade":
        raise ValueError("Texture noise diagnostic requires 1536_cascade")
    seed = None if setting == "original" else int(setting)
    if seed is not None and not 0 <= seed < 2**63:
        raise ValueError("Texture noise seed must be original or a nonnegative signed 64-bit integer")
    pipeline = engine._pipeline
    sampler = pipeline.tex_slat_sampler
    original = sampler.sample
    report = {"complete": False, "texture_noise_seed": setting, "global_seed": params.seed,
              "revision": os.getenv("SPATIALA_REVISION"), "calls": 0,
              "texture_attention_mode": mode, "attention_calls": {"self": 0, "cross": 0}}
    path = Path(directory) / "texture-noise-report.json"
    def save():
        path.write_text(json.dumps(report, indent=2))
    @wraps(original)
    def sample(model, noise, *args, **kwargs):
        report["calls"] += 1
        if report["calls"] != 1 or "concat_cond" not in kwargs:
            raise RuntimeError("Unexpected texture sampler invocation")
        report["original_noise"] = sparse_fingerprint(noise)
        report["shape_condition"] = sparse_fingerprint(kwargs["concat_cond"])
        report["image_condition"] = {k: fingerprint_value(kwargs[k]) for k in ("cond", "neg_cond") if k in kwargs}
        if seed is not None:
            noise = replacement_noise(noise, seed)
        report["effective_noise"] = sparse_fingerprint(noise)
        if report["original_noise"]["coords"] != report["effective_noise"]["coords"]:
            raise RuntimeError("Texture noise substitution changed sparse coordinates")
        save()
        with texture_attention(mode, report):
            result = original(model, noise, *args, **kwargs)
        if mode == "hybrid" and not all(report["attention_calls"].values()):
            raise RuntimeError("Texture hybrid diagnostic did not observe both self and cross attention")
        report["sampled_texture_latent"] = sparse_fingerprint(result.samples)
        report["complete"] = True
        save()
        return result
    save()
    try:
        with patch.object(sampler, "sample", sample):
            yield
    finally:
        save()
