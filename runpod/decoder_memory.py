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


def expand_c2s_pair(h, x, subdivision, norm):
    """Expand two C2S branches once, in parent/child order, with shared coords.

    The main output is normalized/activated before writing its slice. Only
    compact skip features are retained, never the full repeated skip tensor.
    Caller must use the original path for a pre-existing channel2spatial cache.
    """
    sub = subdivision.feats
    if sub.ndim != 2 or sub.shape != (len(h.feats), 8) or len(x.feats) != len(h.feats):
        raise ValueError("Invalid C2S subdivision")
    n = int(sub.sum().item())
    if not n:
        raise ValueError("Empty C2S expansion")
    hf = h.feats.reshape(len(h.feats), 8, -1)
    xf = x.feats.reshape(len(x.feats), 8, -1)
    coords = h.coords.new_empty((n, 4))
    main = h.feats.new_empty((n, hf.shape[-1]))
    skip = x.feats.new_empty((n, xf.shape[-1]))
    offset = 0
    step = max(1, rows()//8)
    for start in range(0, len(h.feats), step):
        end = min(start+step, len(h.feats))
        pairs = sub[start:end].nonzero()
        parent, child = pairs.unbind(1)
        if not len(parent):
            continue
        parent = parent + start
        stop = offset + len(parent)
        co = h.coords.index_select(0, parent)
        co[:, 1:] *= 2
        for axis in range(3):
            co[:, axis+1] += (child // (2**axis) % 2).to(co.dtype)
        coords[offset:stop].copy_(co)
        main[offset:stop].copy_(F.silu(norm(hf[parent, child])))
        skip[offset:stop].copy_(xf[parent, child])
        offset = stop
        del pairs, parent, child, co
    if offset != n:
        raise RuntimeError("C2S expansion coverage mismatch")
    out = type(h)(main, coords, None if h._shape is None else torch.Size([h._shape[0], hf.shape[-1]]))
    out._scale = tuple(s/2 for s in h._scale)
    return out, skip


def add_compact_skip(h, skip):
    """In-place addition into a fresh convolution output, bounded skip expansion."""
    if len(h) != len(skip) or h.shape[1] % skip.shape[1]:
        raise ValueError("Invalid C2S skip shape")
    repeat = h.shape[1]//skip.shape[1]
    for start in range(0, len(h), rows()):
        end = min(start+rows(), len(h))
        h[start:end].add_(skip[start:end].repeat_interleave(repeat, dim=1))
    return h
