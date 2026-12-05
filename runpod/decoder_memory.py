"""Bound row-independent inference workspaces without changing sparse topology."""
import os
import torch
import torch.nn.functional as F

def rows():
    n = int(os.getenv("SPATIALA_DECODER_CHUNK_ROWS", "131072"))
    if n < 1:
        raise ValueError("SPATIALA_DECODER_CHUNK_ROWS must be positive")
    return n

def enabled(module):
    return not module.training and not torch.is_grad_enabled()

def chunk_rows(feats, fn, chunk=None):
    """Allocate the output once; do not retain a list of chunk outputs."""
    chunk = rows() if chunk is None else chunk
    if chunk < 1:
        raise ValueError("chunk must be positive")
    if len(feats) <= chunk:
        return fn(feats)
    result = None
    for start in range(0, len(feats), chunk):
        end = min(start + chunk, len(feats))
        part = fn(feats[start:end])
        if result is None:
            result = part.new_empty((len(feats), *part.shape[1:]))
        result[start:end].copy_(part)
        del part
    return result

def convnext_residual(h, x, norm, mlp):
    chunk = rows()
    if len(h) <= chunk:
        return mlp(norm(h)) + x
    # Residual addition also stays bounded. Keep original input immutable.
    result = None
    for start in range(0, len(h), chunk):
        end = min(start + chunk, len(h))
        part = mlp(norm(h[start:end])) + x[start:end]
        if result is None:
            result = part.new_empty((len(h), *part.shape[1:]))
        result[start:end].copy_(part)
        del part
    return result

def decoder_head(feats, dtype, output_layer):
    def head(part):
        part = part.to(dtype=dtype)
        part = F.layer_norm(part, part.shape[-1:])
        return F.linear(part, output_layer.weight, output_layer.bias)
    return chunk_rows(feats, head)

def evict_neighbors(tensor, *, all_scales=False):
    """Remove only recomputable FlexGEMM neighbor maps, not subdivisions/layout."""
    caches = tensor._spatial_cache.values() if all_scales else (tensor.get_spatial_cache(),)
    for cache in caches:
        for key in tuple(cache):
            if key.startswith("SubMConv3d_neighbor_cache_"):
                del cache[key]

def release_cache(tensor):
    if tensor.feats.is_cuda:
        torch.cuda.empty_cache()
