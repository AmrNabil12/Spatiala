"""Compare the same converter inputs, defined tensor results and live workspace."""
import hashlib
import sys
import types
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from runpod.mesh_workspace import patched_source, RELATIVE_PATH


SOURCE = Path(__file__).resolve().parents[1] / "o-voxel" / RELATIVE_PATH


class CpuHash:
    def hashmap_insert_3d_idx_as_val_cuda(self, keys, values, coords, w, h, d):
        self.table = torch.full((w, h, d), 0xffffffff, dtype=torch.long)
        self.table[tuple(coords[:, 1:].long().T)] = torch.arange(len(coords))

    def hashmap_lookup_3d_cuda(self, keys, values, coords, w, h, d):
        pos = coords[:, 1:].long()
        valid = ((pos >= 0) & (pos < torch.tensor([w, h, d]))).all(1)
        result = torch.full((len(coords),), 0xffffffff, dtype=torch.long)
        result[valid] = self.table[tuple(pos[valid].T)]
        return result.to(torch.uint32)


class Lifetime(TorchDispatchMode):
    def __init__(self, fingerprint):
        super().__init__()
        self.fingerprint = fingerprint
        self.operations = []
        self.neighbors = {}
        self.live_at_where = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.where.self:
            self.live_at_where = sum(n for ref, n in self.neighbors.values() if ref() is not None)
        result = func(*args, **(kwargs or {}))
        if isinstance(result, torch.Tensor):
            if self.fingerprint:
                # Empty allocations have no defined values until written.
                checksum = None
                if not str(func).startswith("aten.empty"):
                    checksum = hashlib.sha256(result.detach().cpu().contiguous().numpy().tobytes()).digest()
                self.operations.append((str(func), result.dtype, tuple(result.shape), checksum))
            if result.ndim == 4 and tuple(result.shape[1:]) == (3, 4, 3):
                self.neighbors["all"] = weakref.ref(result), result.nbytes
            if func == torch.ops.aten.index.Tensor and result.ndim == 3 and tuple(result.shape[1:]) == (4, 3):
                self.neighbors["connected"] = weakref.ref(result), result.nbytes
        return result


def convert(source, coords, vertices, flags, weights, size, fingerprint):
    root = types.ModuleType("mesh_fixture")
    if coords.is_cuda:
        from o_voxel import _C
        root._C = _C
    else:
        root._C = CpuHash()
    namespace = {"__package__": "mesh_fixture.convert"}
    with patch.dict(sys.modules, {"mesh_fixture": root}):
        exec(compile(source, str(SOURCE), "exec"), namespace)
    with Lifetime(fingerprint) as stats:
        mesh = namespace["flexible_dual_grid_to_mesh"](
            coords, vertices, flags, weights, [[-.5] * 3, [.5] * 3], grid_size=size)
    return mesh, stats


def compare(size, variant, device="cpu", fingerprint=True):
    axis = torch.arange(size, dtype=torch.int32)
    coords = torch.cartesian_prod(axis, axis, axis)
    gen = torch.Generator().manual_seed(42)
    vertices = torch.rand((len(coords), 3), generator=gen)
    weights = torch.rand((len(coords), 1), generator=gen)
    flags = torch.ones_like(coords, dtype=torch.bool)
    if variant == "ties":
        weights.fill_(1)
        flags[1::3] = False
    elif variant == "empty":
        flags.fill_(False)
    elif variant == "geometric":
        weights = None
    # Match the LF source installed by the Linux image on Windows checkouts too.
    original = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    inputs = (coords.to(device), vertices.to(device), flags.to(device),
              None if weights is None else weights.to(device), size, fingerprint)
    (a, f), before = convert(original, *inputs)
    (b, g), after = convert(patched_source(original), *inputs)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(f, g, rtol=0, atol=0)
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    assert torch.equal(f.contiguous().view(torch.uint8), g.contiguous().view(torch.uint8))
    assert before.operations == after.operations
    return len(a), len(f), before.live_at_where, after.live_at_where, len(before.operations)


class MeshWorkspaceTests(unittest.TestCase):
    def test_mesh_and_workspace_lifetime(self):
        for case in ("weighted", "ties", "empty", "geometric"):
            with self.subTest(case=case):
                vertices, faces, before, after, operations = compare(5, case)
                self.assertGreater(operations, 0)
                self.assertEqual(vertices, 125)
                self.assertEqual(faces == 0, case == "empty")
                self.assertGreaterEqual(before, vertices * 144)
                self.assertEqual(after, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a Spatiala CUDA worker")
    def test_native_cuda_canary(self):
        import importlib.util
        if importlib.util.find_spec("o_voxel") is None:
            self.skipTest("requires native o_voxel")
        for variant in ("weighted", "ties"):
            vertices, faces, before, after, _ = compare(24, variant, device="cuda", fingerprint=False)
            self.assertGreater(faces, 0)
            self.assertGreaterEqual(before, vertices * 144)
            self.assertEqual(after, 0)

    def test_rejects_unrecognized_runtime(self):
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            patched_source(b"another release")
