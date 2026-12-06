import os
from pathlib import Path
import unittest
from unittest.mock import patch
import torch

from runpod.memory_only import (enabled, patched_pipeline, ANCHOR, REPLACEMENT,
    offload_meshes, restore_meshes, patched_decoder, C2S_ANCHOR, C2S_REPLACEMENT,
    release_backward_workspace, offload_residual, restore_residual)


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


    def test_decoder_patch_preserves_all_original_operators(self):
        path = Path(__file__).resolve().parents[1] / "trellis2/models/sc_vaes/sparse_unet_vae.py"
        source = path.read_text()
        changed = patched_decoder(source)
        self.assertEqual(changed.replace(C2S_REPLACEMENT, C2S_ANCHOR, 1), source)
        with self.assertRaises(ValueError):
            patched_decoder(source.replace(C2S_ANCHOR, ""))

    def test_residual_noop_on_cpu_and_grad_enabled(self):
        from types import SimpleNamespace
        x = SimpleNamespace(feats=torch.ones(2, 4))
        with patch.dict(os.environ, {"SPATIALA_MEMORY_ONLY":"1"}):
            self.assertEqual(release_backward_workspace(x),0)
            h, device = offload_residual(x)
            self.assertIs(h,x)
            self.assertIsNone(device)
            self.assertIs(restore_residual(h,device),x)

    @unittest.skipUnless(torch.cuda.is_available(), "real CUDA roundtrip")
    def test_residual_roundtrip_preserves_features_and_metadata(self):
        from types import SimpleNamespace
        class Sparse:
            def __init__(self, feats, coords, cache):
                self.feats, self.coords, self.cache = feats, coords, cache
            def replace(self, feats):
                return Sparse(feats, self.coords, self.cache)
        # Small fixture: force the size threshold by using the exact same
        # whole-tensor replace/copy sequence rather than allocating 512 MiB.
        x = Sparse(torch.randn(16, 8,device="cuda",dtype=torch.float16),object(),object())
        host = x.replace(x.feats.to("cpu"))
        actual = restore_residual(host,x.feats.device)
        self.assertTrue(torch.equal(actual.feats.view(torch.uint8),x.feats.view(torch.uint8)))
        self.assertIs(actual.coords,x.coords)
        self.assertIs(actual.cache,x.cache)

    def test_only_backward_fields_released(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import runpod.memory_only as memory
        class FakeTensor:
            is_cuda = True
            def numel(self): return 16
            def element_size(self): return 4
        Cache = type("SubMConv3dNeighborCache", (), {"__module__":"flex_gemm.ops.spconv.submanifold_conv3d"})
        cache = Cache()
        forward = object()
        cache.neighbor_map = forward
        cache.sorted_idx = forward
        cache.gray_code = forward
        cache.valid_kernel_32 = forward
        for key in memory.BACKWARD_FIELDS:
            setattr(cache,key,FakeTensor())
        x = SimpleNamespace(feats=FakeTensor(), get_spatial_cache=lambda:{"SubMConv3d_neighbor_cache_test":cache})
        with patch.dict(os.environ, {"SPATIALA_MEMORY_ONLY":"1"}), patch("torch.is_grad_enabled",return_value=False), patch("torch.Tensor",FakeTensor):
            self.assertEqual(release_backward_workspace(x),0)
            with memory.final_shape_decode():
                self.assertEqual(release_backward_workspace(x),192)
                self.assertEqual(release_backward_workspace(x),0)
            self.assertFalse(memory.backward_release_enabled())
        self.assertIs(cache.neighbor_map,forward)
        self.assertIs(cache.sorted_idx,forward)
        self.assertIs(cache.gray_code,forward)
        self.assertIs(cache.valid_kernel_32,forward)
        self.assertTrue(all(not hasattr(cache,k) for k in memory.BACKWARD_FIELDS))


    def test_backward_release_scope_restores_on_exception(self):
        import runpod.memory_only as memory
        with patch.dict(os.environ, {"SPATIALA_MEMORY_ONLY":"1",
                                      "SPATIALA_RELEASE_UPSAMPLE_CACHE":"0"}):
            self.assertFalse(memory.backward_release_enabled())
            with self.assertRaises(RuntimeError):
                with memory.final_shape_decode():
                    self.assertTrue(memory.backward_release_enabled())
                    raise RuntimeError("test")
            self.assertFalse(memory.backward_release_enabled())
            with patch.dict(os.environ, {"SPATIALA_RELEASE_UPSAMPLE_CACHE":"1"}):
                self.assertTrue(memory.backward_release_enabled())
