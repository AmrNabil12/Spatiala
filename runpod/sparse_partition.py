"""Inference-only sparse convolution with bounded local maps and exact halos.

Partition metadata is built on CPU. Only one halo-inclusive tile is resident on
GPU at a time; the result is scattered back into the original sparse row order.
The native FlexGEMM operation, weights, bias, and dilation are unchanged.
"""
import contextvars
import functools
import logging
import os

import numpy as np
import torch

_SCOPE = contextvars.ContextVar("spatiala_decoder_partition", default=False)
LOG = logging.getLogger(__name__)


def decoder_scope(fn):
    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        token = _SCOPE.set(not self.training and not torch.is_grad_enabled())
        try:
            return fn(self, *args, **kwargs)
        finally:
            _SCOPE.reset(token)
    return wrapped


def _positive(name, default):
    value = int(os.getenv(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def tile_rows():
    return _positive("SPATIALA_SPARSE_TILE_ROWS", 1048576)


def inference_active(module):
    return _SCOPE.get() and not module.training and not torch.is_grad_enabled()


def should_partition(module, x):
    if not inference_active(module) or not x.feats.is_cuda:
        return False
    tier = os.getenv("SPATIALA_GPU_TIER", "48")
    threshold = _positive("SPATIALA_SPARSE_PARTITION_THRESHOLD", 4000000 if tier == "24" else 12000000)
    return len(x.feats) >= threshold


def partitions(coords, halo, cap):
    """Yield (global halo rows, core positions within halo rows).

    Cores form disjoint half-open boxes. A child only filters its parent's
    halo-inclusive candidates, so no whole-grid scan per tile is required.
    Batch coordinates never receive a halo. Input row order is preserved.
    """
    if coords.ndim != 2 or coords.shape[1] != 4 or len(halo) != 4 or halo[0] != 0:
        raise ValueError("Expected batch + 3 spatial coordinates and a spatial halo")
    if cap < 1 or any(r < 0 for r in halo):
        raise ValueError("Invalid tile row cap or halo")
    if not len(coords):
        return
    lo = tuple(int(v) for v in coords.min(axis=0))
    hi = tuple(int(v)+1 for v in coords.max(axis=0))

    def visit(ids, lo, hi):
        if not len(ids):
            return
        # Drop halo-only boxes even when their candidate count exceeds cap.
        # This also prevents an empty core from producing a false cap failure.
        core = np.ones(len(ids), dtype=np.bool_)
        for axis in range(4):
            if halo[axis]:
                col = coords[ids, axis]
                core &= (col >= lo[axis]) & (col < hi[axis])
        if not core.any():
            return
        if len(ids) <= cap:
            yield ids, np.flatnonzero(core)
            return
        del core
        axis = max(range(4), key=lambda a: hi[a]-lo[a])
        if hi[axis]-lo[axis] <= 1:
            # Even a single core coordinate cannot fit its halo. Do not silently
            # truncate neighbors or fall back to an unbounded allocation.
            raise RuntimeError("Sparse tile cap too small for a complete neighborhood")
        mid = (lo[axis]+hi[axis])//2
        col = coords[ids, axis]
        left_hi = list(hi)
        left_hi[axis] = mid
        right_lo = list(lo)
        right_lo[axis] = mid
        yield from visit(ids[col < mid+halo[axis]], lo, tuple(left_hi))
        yield from visit(ids[col >= mid-halo[axis]], tuple(right_lo), hi)

    # uint32 is sufficient for all supported workloads, but NumPy indexing and
    # torch.index_select use signed integer indices. Keep host indices int64.
    yield from visit(np.arange(len(coords), dtype=np.int64), lo, hi)


def partitioned_conv(feats, coords, shape, weight, bias, dilation, conv, cap=None):
    if torch.is_grad_enabled():
        raise RuntimeError("Partitioned convolution is inference-only")
    # FlexGEMM checks ctx.needs_input_grad rather than outer grad mode.
    # Detach aliases (no copies) to select its forward-only map builder.
    feats, weight = feats.detach(), weight.detach()
    bias = None if bias is None else bias.detach()
    cap = tile_rows() if cap is None else cap
    if cap < 1:
        raise ValueError("Tile cap must be positive")
    if len(feats) != len(coords):
        raise ValueError("Sparse feature/coordinate mismatch")
    if not len(feats):
        out, _ = conv(feats, coords, shape, weight, bias, None, dilation)
        return out
    # Native FlexGEMM kernels use spatial order matching the supplied weight
    # dimensions. Only odd kernels are supported by this symmetric-halo path.
    kernel = tuple(int(k) for k in weight.shape[1:4])
    dilation = (dilation,)*3 if isinstance(dilation, int) else tuple(dilation)
    if len(dilation) != 3 or any(k % 2 != 1 for k in kernel) or any(d < 1 for d in dilation):
        raise ValueError("Partitioned sparse convolution requires odd kernels and positive dilation")
    # Use the largest radius on every axis; conservative for anisotropic kernels
    # and independent of the backend's XYZ versus ZYX convention.
    radius = max((k//2)*d for k in kernel for d in dilation)
    cpu_coords = coords.detach().cpu().contiguous().numpy()
    result = None
    count = tiles = max_rows = 0
    for ids, core in partitions(cpu_coords, (0,radius,radius,radius), cap):
        idx = torch.from_numpy(ids).to(feats.device)
        local_feats = feats.index_select(0, idx)
        local_coords = coords.index_select(0, idx)
        # Keep original coordinates and global shape. The local map indexes
        # only local_feats and must never be attached to a global SparseTensor.
        local_out, cache = conv(local_feats, local_coords, shape, weight, bias, None, dilation)
        del cache
        if result is None:
            result = local_out.new_empty((len(feats), local_out.shape[1]))
        local_core = torch.from_numpy(core).to(feats.device)
        global_core = idx.index_select(0, local_core)
        result.index_copy_(0, global_core, local_out.index_select(0, local_core))
        count += len(core)
        tiles += 1
        max_rows = max(max_rows, len(ids))
        del idx, local_feats, local_coords, local_out, local_core, global_core
    if count != len(feats) or result is None:
        raise RuntimeError(f"Sparse partition coverage mismatch: {count}/{len(feats)}")
    LOG.info("Partitioned FlexGEMM: rows=%d tiles=%d max_halo_rows=%d cap=%d radius=%d",
             len(feats), tiles, max_rows, cap, radius)
    return result
