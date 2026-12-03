"""Check the deployed decode_latent overlay without loading a GPU model."""
import ast
import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
PIPELINE = Path("trellis2/pipelines/trellis2_image_to_3d.py")
OVERLAY = ROOT / "runpod/cumesh-cache.patch"


def load_decode(source):
    # Only the upstream orchestration method is needed for this CPU fixture.
    tree = ast.parse(source)
    pipeline = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Trellis2ImageTo3DPipeline")
    method = next(n for n in pipeline.body if isinstance(n, ast.FunctionDef) and n.name == "decode_latent")
    unit = ast.parse("from __future__ import annotations")
    unit.body.append(method)
    def with_voxels(vertices, faces, **attrs):
        return (vertices, faces, attrs["coords"], attrs["attrs"], attrs["voxel_size"])
    namespace = {"torch": torch, "MeshWithVoxel": with_voxels}
    exec(compile(unit, str(PIPELINE), "exec"), namespace)
    return namespace["decode_latent"]


class CuMeshCacheTests(unittest.TestCase):
    def test_cache_release_precedes_each_native_fill_on_low_vram_only(self):
        stock = (ROOT / PIPELINE).read_bytes().replace(b"\r\n", b"\n")
        with tempfile.TemporaryDirectory() as directory:
            staged = Path(directory) / PIPELINE
            staged.parent.mkdir(parents=True)
            staged.write_bytes(stock)
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(OVERLAY)],
                           cwd=directory, check=True)
            candidate = staged.read_bytes()
            self.assertEqual(hashlib.sha256(candidate).hexdigest(),
                             "bcd19723b59116e62705b675994818b5b43d43018bc40e6d7963e163cf36ded6")
        coords = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
        feats = torch.arange(6, dtype=torch.float32)[None]
        vox = SimpleNamespace(coords=coords, feats=feats, shape=(1, 6), spatial_shape=(4, 4, 4))
        for low_vram in (True, False):
            outputs = []
            for source in (stock, candidate):
                calls = []
                mesh = SimpleNamespace(vertices=feats[:, :3], faces=coords[:, 1:],
                                       fill_holes=lambda: calls.append("fill"))
                def shape(*args):
                    calls.append("shape")
                    return [mesh, mesh], []
                def texture(*args):
                    calls.append("texture")
                    return [vox, vox]
                engine = SimpleNamespace(low_vram=low_vram, pbr_attr_layout={},
                                         decode_shape_slat=shape, decode_tex_slat=texture)
                with patch.object(torch.cuda, "empty_cache", lambda: calls.append("release")):
                    outputs.append(load_decode(source)(engine, None, None, 1024))
                pair = ["release", "fill"] if source == candidate and low_vram else ["fill"]
                self.assertEqual(calls, ["shape", "texture"] + pair * 2)
            for a, b in zip(*outputs):
                self.assertEqual(a[-1], b[-1])
                for original, patched in zip(a[:-1], b[:-1]):
                    self.assertEqual(original.data_ptr(), patched.data_ptr())
                    self.assertTrue(torch.equal(original, patched))
