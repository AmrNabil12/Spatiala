import os
from pathlib import Path
import unittest
from unittest.mock import patch
import torch

from runpod.memory_only import enabled, patched_pipeline, ANCHOR, REPLACEMENT, offload_meshes, restore_meshes


class FakeMesh:
    """CPU tensor bytes plus simulated device residency, without requiring CUDA."""
    def __init__(self, vertices, faces, device):
        self.vertices, self.faces, self.device = vertices, faces, device
    def to(self, device):
        return FakeMesh(self.vertices.clone(), self.faces.clone(), device)


class MemoryOnlyTests(unittest.TestCase):
    def test_opt_in_and_exact_anchor(self):
        with patch.dict(os.environ, {"SPATIALA_MEMORY_ONLY": "0"}):
            self.assertFalse(enabled())
        with patch.dict(os.environ, {"SPATIALA_MEMORY_ONLY": "1"}):
            self.assertTrue(enabled())
        path = Path(__file__).resolve().parents[1] / "trellis2/pipelines/trellis2_image_to_3d.py"
        source = path.read_text()
        changed = patched_pipeline(source)
        self.assertEqual(changed.replace(REPLACEMENT, ANCHOR, 1), source)
        with self.assertRaises(ValueError):
            patched_pipeline(source.replace(ANCHOR, ""))
        with self.assertRaises(ValueError):
            patched_pipeline(source + ANCHOR)

    def test_whole_mesh_roundtrip_keeps_bytes_and_order(self):
        v = torch.tensor([[.1, .2, -.3], [-.3, .2, .5], [0., 0., 0.]], dtype=torch.float32)
        f = torch.tensor([[2, 0, 1], [1, 2, 0]], dtype=torch.int32)
        source = [FakeMesh(v, f, "cuda:0")]
        host, devices = offload_meshes(source)
        self.assertEqual(host[0].device, "cpu")
        self.assertEqual(devices, ["cuda:0"])
        result = restore_meshes(host, devices)
        self.assertEqual(result[0].device, "cuda:0")
        self.assertTrue(torch.equal(result[0].vertices.view(torch.uint8), v.view(torch.uint8)))
        self.assertTrue(torch.equal(result[0].faces.view(torch.uint8), f.view(torch.uint8)))
        self.assertEqual(result[0].vertices.dtype, v.dtype)
        self.assertEqual(result[0].faces.dtype, f.dtype)
        with self.assertRaises(ValueError):
            restore_meshes(host, [])

    @unittest.skipUnless(torch.cuda.is_available(), "native CUDA qualification")
    def test_native_full_tensor_exact_parity(self):
        from runpod.memory_only import validate_native_forward_cache
        validate_native_forward_cache()
