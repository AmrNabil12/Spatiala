import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from runpod.decoder_memory import chunk_rows, convnext_residual, decoder_head, evict_neighbors
from runpod.decoder_runtime import patch_decoder, patch_geometry, patch_pipeline
from runpod.mesh_workspace import patched_source
from test_mesh_workspace import convert, SOURCE

ROOT = Path(__file__).resolve().parents[1]

class DecoderMemoryTests(unittest.TestCase):
    def test_row_equivalence_and_bound(self):
        for dtype in (torch.float32, torch.float16):
            torch.manual_seed(42)
            x = torch.randn(37, 32, dtype=dtype)
            h = torch.randn_like(x)
            norm = nn.LayerNorm(32).to(dtype)
            mlp = nn.Sequential(nn.Linear(32,128), nn.SiLU(), nn.Linear(128,32)).to(dtype)
            head = nn.Linear(32,7)
            seen = []
            with torch.no_grad(), patch.dict("os.environ", {"SPATIALA_DECODER_CHUNK_ROWS": "8"}):
                result = convnext_residual(h,x,norm,mlp)
                torch.testing.assert_close(result, mlp(norm(h))+x, rtol=2e-3, atol=2e-3)
                actual = decoder_head(h, torch.float32, head)
                expected = head(F.layer_norm(h.float(), (32,)))
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(chunk_rows(h, lambda v: (seen.append(len(v)) or v * 2)), h*2)
                self.assertLessEqual(max(seen),8)
                torch.testing.assert_close(chunk_rows(h, lambda v: F.silu(norm(v))), F.silu(norm(h)), rtol=2e-3, atol=2e-3)
                self.assertEqual(chunk_rows(h[:0], lambda v:v).shape, (0,32))

    def test_cache_eviction_preserves_subdivision(self):
        cache = {"SubMConv3d_neighbor_cache_3x3": object(), "subdivision": object(), "layout": object()}
        tensor = types.SimpleNamespace(_spatial_cache={"a":cache}, get_spatial_cache=lambda:cache)
        evict_neighbors(tensor, all_scales=True)
        self.assertEqual(set(cache), {"subdivision","layout"})

    def test_patches_compile_and_pin(self):
        src = (ROOT / "trellis2/models/sc_vaes/sparse_unet_vae.py").read_text()
        compile(patch_decoder(src), "decoder", "exec")
        with self.assertRaises(ValueError):
            patch_decoder(src+"\n")
        pipe = (ROOT / "trellis2/pipelines/trellis2_image_to_3d.py").read_text()
        compile(patch_pipeline(pipe), "pipeline", "exec")

    def test_weighted_geometry_exact_across_chunks(self):
        import runpod.geometry_memory as gm
        raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")
        updated = patch_geometry(patched_source(raw).decode())
        coords = torch.cartesian_prod(*[torch.arange(5,dtype=torch.int32)]*3)
        torch.manual_seed(42)
        vertices = torch.rand(len(coords),3)
        for mode in ("random", "ties", "empty"):
            flags = torch.rand(len(coords),3) > .3
            weights = torch.rand(len(coords),1)
            if mode == "ties":
                weights.fill_(1)
            if mode == "empty":
                flags.zero_()
            args = (coords, vertices, flags, weights, 5, False)
            expected, _ = convert(raw, *args)
            with patch.dict(sys.modules, {"geometry_memory":gm}), patch.dict("os.environ", {"SPATIALA_GEOMETRY_CHUNK_ROWS":"7"}):
                actual, _ = convert(updated, *args)
            for a,b in zip(actual,expected):
                self.assertTrue(torch.equal(a,b), mode)

    @unittest.skipUnless(torch.cuda.is_available(), "requires real CUDA")
    def test_cuda_row_equivalence(self):
        x = torch.randn(4099,32,device="cuda",dtype=torch.float16)
        norm = nn.LayerNorm(32,device="cuda",dtype=torch.float16)
        mlp = nn.Sequential(nn.Linear(32,128),nn.SiLU(),nn.Linear(128,32)).cuda().half()
        with torch.no_grad(), patch.dict("os.environ", {"SPATIALA_DECODER_CHUNK_ROWS":"257"}):
            torch.testing.assert_close(convnext_residual(x,x,norm,mlp),mlp(norm(x))+x,rtol=2e-3,atol=2e-3)
