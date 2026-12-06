"""Optional read-only comparison evidence for identical-input, same-GPU runs.

No numerical operators, GPU allocations for hashing, geometry repairs, quality
gates or geometry dumps. CPU transfers are synchronous and can add latency.
"""
import hashlib
from pathlib import Path
import os


def fingerprint_value(value):
    import numpy as np
    import torch
    from PIL import Image

    if isinstance(value, torch.Tensor):
        # Contiguous conversion and dtype view happen ONLY after CPU transfer.
        host = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        return {"shape": list(value.shape), "dtype": str(value.dtype),
                "sha256": hashlib.sha256(memoryview(host.numpy())).hexdigest()}
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {"shape": list(array.shape), "dtype": str(array.dtype),
                "sha256": hashlib.sha256(memoryview(array).cast("B")).hexdigest()}
    if isinstance(value, Image.Image):
        return {"size": list(value.size), "mode": value.mode,
                "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
    if isinstance(value, (list, tuple)):
        return [fingerprint_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): fingerprint_value(v) for k, v in value.items()}
    if hasattr(value, "vertices") and hasattr(value, "faces"):
        result = {"vertices": fingerprint_value(value.vertices),
                  "faces": fingerprint_value(value.faces)}
        # MeshWithVoxel has original voxel attributes. Read only the
        # actual tensor fields; don't query derived geometry or normals.
        for key in ("coords", "attrs"):
            if hasattr(value, key):
                result[key] = fingerprint_value(getattr(value, key))
        return result
    if hasattr(type(value), "feats") and hasattr(type(value), "coords"):
        return {"feats": fingerprint_value(value.feats),
                "coords": fingerprint_value(value.coords)}
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return type(value).__name__


def runtime_provenance():
    import importlib.util
    from importlib.metadata import version, PackageNotFoundError
    result = {"packages": {}, "sources": {}}
    for name in ("torch", "torchvision", "transformers", "flash_attn", "flex_gemm",
                 "cumesh", "nvdiffrast", "o_voxel", "triton"):
        try:
            result["packages"][name] = version(name)
        except PackageNotFoundError:
            result["packages"][name] = "unknown"
    for name in ("flex_gemm.kernels.cuda", "flex_gemm.ops.spconv.submanifold_conv3d",
                 "cumesh.remeshing", "o_voxel.postprocess", "trellis2.models.sc_vaes.sparse_unet_vae"):
        try:
            spec = importlib.util.find_spec(name)
            if spec and spec.origin and Path(spec.origin).is_file():
                with Path(spec.origin).open("rb") as stream:
                    digest = hashlib.sha256()
                    for block in iter(lambda: stream.read(1024**2), b""):
                        digest.update(block)
                result["sources"][name] = digest.hexdigest()
        except (ImportError, OSError, ValueError):
            pass
    cache = os.getenv("FLEX_GEMM_AUTOTUNE_CACHE_PATH")
    if cache and Path(cache).is_file():
        result["autotune_cache_sha256"] = hashlib.sha256(Path(cache).read_bytes()).hexdigest()
    return result
