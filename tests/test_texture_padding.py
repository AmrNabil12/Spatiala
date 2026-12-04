import ast
import hashlib
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from runpod.texture_padding import extend_uv_padding


class TexturePaddingTests(unittest.TestCase):
    def test_two_islands_preserve_samples_and_use_one_donor_across_maps(self):
        # A renderer samples the empty gutter as well as the covered edge.
        covered = np.array([[True, False, False, False, True]])
        rgba = np.array([[[194, 150, 117, 255], [0]*4, [0]*4, [0]*4, [0]*4]], dtype=np.uint8)
        rough = np.array([73, 0, 0, 0, 189], dtype=np.uint8).reshape(1, 5, 1)
        metal = np.array([4, 0, 0, 0, 220], dtype=np.uint8).reshape(1, 5, 1)
        source = np.concatenate((rgba, rough, metal), axis=-1)
        extend_uv_padding(covered, rgba, rough, metal)
        result = np.concatenate((rgba, rough, metal), axis=-1)
        np.testing.assert_array_equal(result[covered], source[covered])
        np.testing.assert_array_equal(result[0, 1], source[0, 0])
        np.testing.assert_array_equal(result[0, 3], source[0, 4])
        self.assertIn(tuple(result[0, 2]), {tuple(pixel) for pixel in source[covered]})

    def test_full_and_empty_coverage(self):
        tex = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        before = tex.copy()
        extend_uv_padding(np.ones((2, 4), dtype=bool), tex)
        np.testing.assert_array_equal(tex, before)
        with self.assertRaisesRegex(ValueError, 'no covered UV texels'):
            extend_uv_padding(np.zeros((2, 4), dtype=bool), tex)

    def test_installed_exporter_preserves_surface_samples_and_pbr_shapes(self):
        root = Path(__file__).resolve().parents[1]
        relative = Path('o_voxel/postprocess.py')
        stock = (root / 'o-voxel' / relative).read_bytes().replace(b'\r\n', b'\n')
        self.assertEqual(hashlib.sha256(stock).hexdigest(),
                         'ef51a1ba0f2748ffb4c265b47d382cee956f23c6a52d0f3587e6d8beccb7e54a')
        with tempfile.TemporaryDirectory() as directory:
            staged = Path(directory) / relative
            staged.parent.mkdir(parents=True)
            staged.write_bytes(stock)
            subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '--unidiff-zero',
                            str(root / 'runpod/texture-padding.patch')], cwd=directory, check=True)
            source = staged.read_text(encoding='utf-8')

        # Execute the actual installed exporter's CPU material assembly, without
        # importing its CUDA rasterizer or substituting a rewritten assembly.
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'to_glb')
        def assigns(node, name):
            return isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets)
        first = next(i for i, node in enumerate(function.body)
                     if assigns(node, 'mask') and isinstance(node.value, ast.Call)
                     and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'numpy')
        last = next(i for i, node in enumerate(function.body) if assigns(node, 'vertices_np'))
        block = ast.Module(body=function.body[first:last], type_ignores=[])
        covered = np.zeros((3, 5), dtype=bool)
        covered[0, 0] = covered[2, 4] = True
        attrs = torch.arange(90, dtype=torch.float32).reshape(3, 5, 6) / 255
        samples = np.clip(attrs.numpy() * 255, 0, 255).astype(np.uint8)
        namespace = dict(np=np, attrs=attrs, mask=torch.from_numpy(covered.copy()),
                         attr_layout={'base_color': slice(0, 3), 'metallic': slice(3, 4),
                                      'roughness': slice(4, 5), 'alpha': slice(5, 6)},
                         extend_uv_padding=extend_uv_padding, Image=Image, remesh=True,
                         trimesh=SimpleNamespace(visual=SimpleNamespace(material=SimpleNamespace(
                             PBRMaterial=lambda **kwargs: kwargs))))
        exec(compile(block, str(relative), 'exec'), namespace)
        material = namespace['material']
        rgba = np.array(material['baseColorTexture'])
        packed = np.array(material['metallicRoughnessTexture'])
        self.assertEqual(rgba.shape, (3, 5, 4))
        self.assertEqual(packed.shape, (3, 5, 3))
        np.testing.assert_array_equal(rgba[covered], samples[covered][:, [0, 1, 2, 5]])
        np.testing.assert_array_equal(packed[..., 1][covered], samples[..., 4][covered])
        np.testing.assert_array_equal(packed[..., 2][covered], samples[..., 3][covered])
        np.testing.assert_array_equal(packed[..., 0], 0)
