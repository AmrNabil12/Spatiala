"""Optional memory-only inference changes; no new numerical processing.

Preserve the accepted d6e02cd gradient flags and native convolution path.
Only move inactive complete tensors or release storage after its last read.
No replacement convolution, changed precision, sampling or geometry math.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import os
from pathlib import Path

LOG = logging.getLogger(__name__)


def enabled():
    return os.getenv("SPATIALA_MEMORY_ONLY", "0") == "1"


_FINAL_SHAPE_DECODE = ContextVar("spatiala_final_shape_decode", default=False)


@contextmanager
def final_shape_decode():
    token = _FINAL_SHAPE_DECODE.set(True)
    try:
        yield
    finally:
        _FINAL_SHAPE_DECODE.reset(token)


def backward_release_enabled():
    # Keep cascade upsample cache objects exactly as the accepted baseline.
    # The final shape decode is the only place that needs these deletions.
    # Explicit comparison override reproduces d90063f's old scope.
    return enabled() and (_FINAL_SHAPE_DECODE.get() or
                          os.getenv("SPATIALA_RELEASE_UPSAMPLE_CACHE", "0") == "1")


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


# The stock pipeline file is SHA-verified by Docker before the existing CuMesh
# cache-release patch. Match its exact decode_latent sequence after that patch.
ANCHOR = """        meshes, subs = self.decode_shape_slat(shape_slat, resolution)
        tex_voxels = self.decode_tex_slat(tex_slat, subs)
        out_mesh = []
"""
REPLACEMENT = """        from memory_only import enabled, offload_meshes, restore_meshes, final_shape_decode
        with final_shape_decode():
            meshes, subs = self.decode_shape_slat(shape_slat, resolution)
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



# This is a private cache owned by the native backend. Its backward-only
# tensors have no readers during this inference call. Preserve all forward
# data and the original native cache construction; never detach weights.
BACKWARD_FIELDS = ("valid_signal_i", "valid_signal_o", "valid_signal_seg")


def release_backward_workspace(tensor):
    """Release only unused backward arrays after the last convolution at a scale.

    The native forward path uses neighbor_map, sorted_idx and the forward
    valid-kernel callbacks, not these three backward indexing arrays.
    The entire forward cache and all subdivision/coordinate data stay intact.
    """
    import torch
    if not backward_release_enabled() or torch.is_grad_enabled() or not tensor.feats.is_cuda:
        return 0
    released = 0
    for key, cache in tensor.get_spatial_cache().items():
        if not key.startswith("SubMConv3d_neighbor_cache_"):
            continue
        if type(cache).__name__ != "SubMConv3dNeighborCache" or not type(cache).__module__.startswith("flex_gemm."):
            continue
        for field in BACKWARD_FIELDS:
            value = getattr(cache, field, None)
            if isinstance(value, torch.Tensor) and value.is_cuda:
                released += value.numel() * value.element_size()
                delattr(cache, field)
        # No other fields are replaced, deleted, moved or recomputed.
    if released:
        LOG.info("Memory-only: released %d bytes of unused native backward indexing", released)
    return released


def offload_residual(x):
    """The expanded residual is not read during norm2, SiLU or conv2.

    Move features only; preserve coordinates, shape, cache and dtype.
    The caller replaces its local tensor reference immediately. Blocking
    copies ensure the original bytes are available before use.
    """
    import torch
    if not enabled() or torch.is_grad_enabled() or not x.feats.is_cuda:
        return x, None
    if x.feats.numel() * x.feats.element_size() < 512 * 1024**2:
        return x, None
    device = x.feats.device
    host = x.replace(x.feats.to("cpu"))
    LOG.info("Memory-only: offloaded idle residual %d bytes", host.feats.numel() * host.feats.element_size())
    return host, device


def restore_residual(x, device):
    return x if device is None else x.replace(x.feats.to(device))


C2S_CLASS = "class SparseResBlockC2S3d(nn.Module):"
C2S_END = "class SparseConvNeXtBlock3d(nn.Module):"
C2S_ANCHOR = """        h = self.conv1(h)
        subdiv_binarized = subdiv.replace(subdiv.feats > 0) if subdiv is not None else None
        h = self.updown(h, subdiv_binarized)
        x = self.updown(x, subdiv_binarized)
        h = h.replace(self.norm2(h.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv2(h)
        h = h + self.skip_connection(x)
"""
C2S_REPLACEMENT = """        h = self.conv1(h)
        from memory_only import release_backward_workspace, offload_residual, restore_residual
        if not self.training:
            release_backward_workspace(h)
        subdiv_binarized = subdiv.replace(subdiv.feats > 0) if subdiv is not None else None
        h = self.updown(h, subdiv_binarized)
        x = self.updown(x, subdiv_binarized)
        residual_device = None
        if not self.training:
            x, residual_device = offload_residual(x)
        h = h.replace(self.norm2(h.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv2(h)
        if not self.training:
            release_backward_workspace(h)
        x = restore_residual(x, residual_device)
        h = h + self.skip_connection(x)
"""


def patched_decoder(source):
    if source.count(C2S_CLASS) != 1 or source.count(C2S_END) != 1:
        raise ValueError("Unexpected baseline decoder classes")
    start = source.index(C2S_CLASS)
    end = source.index(C2S_END, start)
    body = source[start:end]
    if body.count(C2S_ANCHOR) != 1:
        raise ValueError("Unexpected baseline C2S source; refusing memory-only patch")
    result = source[:start] + body.replace(C2S_ANCHOR, C2S_REPLACEMENT, 1) + source[end:]
    compile(result, "sparse_unet_vae.py", "exec")
    return result


def verify_native_contract():
    """Build-time source check, without importing CUDA-initializing modules.

    If the installed native Python forward starts referring to any backward
    field, refuse the build. Do not silently modify an unknown runtime.
    """
    import ast
    from importlib.metadata import distribution
    path = Path(distribution("flex_gemm").locate_file("flex_gemm/ops/spconv/submanifold_conv3d.py"))
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SubMConv3dFunction")
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    for name in ("forward", "_sparse_submanifold_conv_forward"):
        for node in ast.walk(methods[name]):
            if (isinstance(node, ast.Constant) and node.value in BACKWARD_FIELDS
                    or isinstance(node, ast.Attribute) and node.attr in BACKWARD_FIELDS):
                raise ValueError("Native forward reads backward workspace; refuse memory-only patch")
    backward = ast.unparse(methods["_sparse_submanifold_conv_backward"])
    if not all(field in backward for field in BACKWARD_FIELDS):
        raise ValueError("Unexpected native backward cache contract")


if __name__ == "__main__":
    import sys
    path = Path(sys.argv[1])
    decoder = Path(sys.argv[2])
    verify_native_contract()
    path.write_text(patched_pipeline(path.read_text()))
    decoder.write_text(patched_decoder(decoder.read_text()))
