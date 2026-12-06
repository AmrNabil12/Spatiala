"""Optional memory-only inference changes; no new numerical processing.

The native full-tensor convolution uses its existing forward-only cache when
the decoder's parameters do not require gradients. Whole decoded mesh tensors
are kept on the host while the independent texture decoder executes.
"""
import logging
import os
from pathlib import Path

LOG = logging.getLogger(__name__)


def enabled():
    return os.getenv("SPATIALA_MEMORY_ONLY", "0") == "1"


def offload_meshes(meshes):
    # Mesh.to retains vertex/face dtypes, order and values. No processing on CPU.
    devices = [m.device for m in meshes]
    host = [m.to("cpu") for m in meshes]
    LOG.info("Memory-only: decoded shape mesh offloaded (%d vertices, %d faces)",
             sum(len(m.vertices) for m in host), sum(len(m.faces) for m in host))
    return host, devices


def restore_meshes(meshes, devices):
    if len(meshes) != len(devices):
        raise ValueError("Mesh/device count mismatch")
    result = [m.to(device) for m, device in zip(meshes, devices)]
    LOG.info("Memory-only: decoded shape mesh restored to original devices")
    return result


def validate_native_forward_cache():
    """Exact native forward-cache and output canary. No spatial partitioning.

    The same full input, weights, hash ratio, algorithm and dilation are used.
    Fail before model weights are loaded if the installed backend disagrees.
    This small fixture cannot certify every full-resolution geometry.
    """
    import torch
    import flex_gemm
    from flex_gemm.ops.spconv import sparse_submanifold_conv3d
    from trellis2.modules.sparse.conv import config

    flex_gemm.ops.spconv.set_algorithm(config.FLEX_GEMM_ALGO)
    flex_gemm.ops.spconv.set_hashmap_ratio(config.FLEX_GEMM_HASHMAP_RATIO)
    rng = torch.Generator(device="cuda").manual_seed(42)
    coords = torch.cartesian_prod(torch.arange(2), torch.arange(12),
                                  torch.arange(8), torch.arange(6)).int().cuda()
    # Sparse holes and non-lexicographic order, preserving contiguous batches.
    groups = []
    for batch in range(2):
        part = coords[coords[:, 0] == batch]
        groups.append(part[torch.randperm(len(part), generator=rng, device="cuda")[:450]])
    coords = torch.cat(groups).contiguous()
    with torch.no_grad():
        for channels in (32, 64):
            feats = torch.randn(len(coords), channels, device="cuda", dtype=torch.float16, generator=rng)
            weight = (torch.randn(channels, 3, 3, 3, channels, device="cuda",
                                  dtype=torch.float16, generator=rng) * .05).requires_grad_()
            bias = (torch.randn(channels, device="cuda", dtype=torch.float16, generator=rng) * .05).requires_grad_()
            shape = torch.Size([2, channels, 12, 8, 6])
            for dilation in ((1, 1, 1), (2, 1, 1)):
                expected, old = sparse_submanifold_conv3d(
                    feats, coords, shape, weight, bias, None, dilation)
                actual, new = sparse_submanifold_conv3d(
                    feats, coords, shape, weight.detach(), bias.detach(), None, dilation)
                for key in ("neighbor_map", "gray_code", "sorted_idx"):
                    a = getattr(old, key)
                    b = getattr(new, key)
                    if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(
                            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)):
                        raise RuntimeError("Memory-only native cache differs: " + key)
                if any(hasattr(new, key) for key in ("valid_signal_i", "valid_signal_o", "valid_signal_seg")):
                    raise RuntimeError("Memory-only native cache still allocates backward-only arrays")
                if not torch.equal(expected.contiguous().view(torch.uint8),
                                   actual.contiguous().view(torch.uint8)):
                    raise RuntimeError("Memory-only native full convolution output is not bit-identical")
                # Verify the same cache can be used again without changing results.
                expected2, _ = sparse_submanifold_conv3d(
                    feats, coords, shape, weight, bias, old, dilation)
                actual2, _ = sparse_submanifold_conv3d(
                    feats, coords, shape, weight.detach(), bias.detach(), new, dilation)
                if not torch.equal(expected2.contiguous().view(torch.uint8),
                                   actual2.contiguous().view(torch.uint8)):
                    raise RuntimeError("Memory-only native cached convolution differs")
                del expected, actual, expected2, actual2, old, new, _
                LOG.info("Memory-only native parity: channels=%d dilation=%s exact", channels, dilation)
    torch.cuda.synchronize()
    LOG.info("Memory-only native full-tensor forward/cache parity PASSED")


# The stock pipeline file is SHA-verified by Docker before the existing CuMesh
# cache-release patch. Match its exact decode_latent sequence after that patch.
ANCHOR = """        meshes, subs = self.decode_shape_slat(shape_slat, resolution)
        tex_voxels = self.decode_tex_slat(tex_slat, subs)
        out_mesh = []
"""
REPLACEMENT = """        meshes, subs = self.decode_shape_slat(shape_slat, resolution)
        from memory_only import enabled, offload_meshes, restore_meshes
        mesh_devices = None
        if enabled() and self.low_vram and resolution >= 1280:
            meshes, mesh_devices = offload_meshes(meshes)
            torch.cuda.empty_cache()
        tex_voxels = self.decode_tex_slat(tex_slat, subs)
        if mesh_devices is not None:
            del subs
            meshes = restore_meshes(meshes, mesh_devices)
        out_mesh = []
"""


def patched_pipeline(source):
    if source.count(ANCHOR) != 1:
        raise ValueError("Unexpected baseline decode_latent source; refusing memory-only patch")
    result = source.replace(ANCHOR, REPLACEMENT, 1)
    compile(result, "trellis2_image_to_3d.py", "exec")
    return result


if __name__ == "__main__":
    import sys
    path = Path(sys.argv[1])
    path.write_text(patched_pipeline(path.read_text()))
