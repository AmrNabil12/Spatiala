import itertools
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from runpod.material_baking import bake_material_samples, pad_material_edges
from runpod import material_baking


LAYOUT = {'base_color': slice(0, 3), 'metallic': slice(3, 4),
          'roughness': slice(4, 5), 'alpha': slice(5, 6)}


def sparse_reference(features, coords, *, shape, grid, mode):
    """Independent eight-corner reference to FlexGEMM's normalized sampler."""
    lookup = {tuple(row): index for index, row in enumerate(coords.cpu().tolist())}
    result = []
    for point in grid.reshape(-1, 3).cpu().tolist():
        lower = [math.floor(value - 0.5) for value in point]
        total = features.new_zeros(features.shape[1])
        mass = 0.0
        for offset in itertools.product((0, 1), repeat=3):
            xyz = tuple(value + delta for value, delta in zip(lower, offset))
            if any(value < 0 or value >= extent for value, extent in zip(xyz, shape[-3:])):
                continue
            index = lookup.get((0, *xyz))
            if index is None:
                continue
            weight = math.prod(1 - abs(value - corner - 0.5) for value, corner in zip(point, xyz))
            total += features[index] * weight
            mass += weight
        result.append(total / max(mass, 1e-12))
    return torch.stack(result).reshape(1, -1, features.shape[1])


def bake(attrs, coords, points, *, surface=None, device='cpu', chunk_size=524288):
    positions = torch.tensor(points, dtype=torch.float32, device=device).reshape(-1, 3)
    triangles = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], device=device)
    return bake_material_samples(
        torch.tensor(attrs, dtype=torch.float32, device=device),
        torch.tensor(coords, dtype=torch.int32, device=device), LAYOUT,
        grid_size=torch.tensor([8, 8, 8], device=device), projected_positions=positions,
        surface_positions=positions if surface is None else torch.tensor(surface, dtype=torch.float32, device=device),
        source_triangles=triangles.unsqueeze(0).expand(len(positions), -1, -1),
        aabb_min=torch.zeros(3, device=device), voxel_size=torch.ones(3, device=device),
        grid_sample=sparse_reference, chunk_size=chunk_size,
    )


class MaterialBakingTests(unittest.TestCase):
    def test_fully_opaque_volume_matches_upstream_interpolation(self):
        generator = torch.Generator().manual_seed(42)
        coords = list(itertools.product((0, 1), repeat=3))
        attributes = torch.rand(8, 6, generator=generator)
        attributes[:, 5] = 1
        points = (torch.rand(12, 3, generator=generator) + .5).tolist()
        values, valid, _ = bake(attributes.tolist(), coords, points)
        original = sparse_reference(attributes, torch.tensor([[0, *xyz] for xyz in coords]),
                                    shape=torch.Size([1, 6, 8, 8, 8]),
                                    grid=torch.tensor(points).unsqueeze(0), mode='trilinear')[0]
        torch.testing.assert_close(values, original)
        self.assertTrue(valid.all())

    def test_fully_transparent_straight_rgb_is_retained(self):
        attrs = [[.2, .5, .9, .1, .8, 0]]
        values, valid, report = bake(attrs, [[0, 0, 0]], [[.5, .5, .5]])
        torch.testing.assert_close(values, torch.tensor(attrs))
        self.assertTrue(valid.all())
        self.assertEqual(report['zero_alpha_samples'], 1)

    def test_transparent_black_does_not_darken_visible_color(self):
        values, valid, report = bake([[.8, .6, .4, .2, .7, 1], [0, 0, 0, .8, .3, 0]],
                                    [[0, 0, 0], [1, 0, 0]], [[1., .5, .5]])
        torch.testing.assert_close(values[0], torch.tensor([.8, .6, .4, .5, .5, .5]))
        self.assertTrue(valid.all())
        self.assertEqual(report['opacity_reweighted'], 1)

    def test_opaque_black_boundary_is_preserved(self):
        values, valid, report = bake([[.8, .6, .4, .2, .7, 1], [0, 0, 0, .8, .3, 1]],
                                    [[0, 0, 0], [1, 0, 0]], [[1., .5, .5], [1.5, .5, .5]])
        torch.testing.assert_close(values[:, :3], torch.tensor([[.4, .3, .2], [0., 0., 0.]]))
        self.assertTrue(valid.all())
        self.assertEqual(report['opacity_reweighted'], 0)

    def test_constant_translucent_color_and_opacity_are_preserved(self):
        attrs = [[.2, .5, .9, .1, .8, .2]]
        values, valid, _ = bake(attrs, [[0, 0, 0]], [[.9, .7, .8]])
        torch.testing.assert_close(values, torch.tensor(attrs))
        self.assertTrue(valid.all())

    def test_supported_all_zero_material_is_not_missing(self):
        values, valid, report = bake([[0.] * 6], [[0, 0, 0]], [[.5, .5, .5]])
        self.assertTrue(valid.all())
        self.assertEqual(values.count_nonzero(), 0)
        self.assertEqual(report['primary_missing'], 0)

    def test_missing_material_recovers_from_displayed_surface(self):
        values, valid, report = bake([[.2, .3, .4, .5, .6, 1]], [[0, 0, 0]],
                                    [[6., 6., 6.]], surface=[[.5, .5, .5]])
        self.assertTrue(valid.all())
        self.assertEqual(report['surface_recovered'], 1)
        torch.testing.assert_close(values[0, :3], torch.tensor([.2, .3, .4]))

    def test_missing_material_recovers_within_half_a_voxel(self):
        _, valid, report = bake([[.2, .3, .4, .5, .6, 1]], [[0, 0, 0]], [[.5, .5, 1.7]])
        self.assertTrue(valid.all())
        self.assertEqual(report['normal_recovered'], 1)

    def test_distant_missing_sample_is_reported_instead_of_borrowing_a_color(self):
        values, valid, report = bake([[.2, .3, .4, .5, .6, 1]], [[0, 0, 0]], [[6., 6., 6.]])
        self.assertFalse(valid.any())
        self.assertEqual(report['unresolved'], 1)
        self.assertEqual(values.count_nonzero(), 0)

    def test_nonfinite_source_voxel_does_not_contaminate_valid_neighbor(self):
        values, valid, report = bake([[.8, .6, .4, .2, .7, 1], [float('nan'), 0, 0, 0, 0, 1]],
                                    [[0, 0, 0], [1, 0, 0]], [[1., .5, .5]])
        torch.testing.assert_close(values[0], torch.tensor([.8, .6, .4, .2, .7, 1]))
        self.assertTrue(valid.all())
        self.assertEqual(report['nonfinite_voxels'], 1)

    def test_nonfinite_query_is_not_sent_to_the_native_sampler(self):
        _, valid, report = bake([[.2, .3, .4, .5, .6, 1]], [[0, 0, 0]], [[float('nan'), .5, .5]])
        self.assertFalse(valid.any())
        self.assertEqual(report['unresolved'], 1)

    def test_physical_channel_bounds_are_enforced_before_interpolation(self):
        values, valid, report = bake([[-.2, 1.2, .5, -1, 2, 1.1]], [[0, 0, 0]], [[.5, .5, .5]])
        torch.testing.assert_close(values[0], torch.tensor([0., 1., .5, 0., 1., 1.]))
        self.assertTrue(valid.all())
        self.assertEqual(report['clamped_voxels'], 1)

    def test_chunking_does_not_change_results(self):
        args = ([[.8, .6, .4, .2, .7, 1], [0, 0, 0, .8, .3, 0]], [[0, 0, 0], [1, 0, 0]],
                [[1., .5, .5], [.5, .5, .5], [1.5, .5, .5]])
        first = bake(*args)
        second = bake(*args, chunk_size=1)
        torch.testing.assert_close(first[0], second[0])
        self.assertEqual(first[2], second[2])

    def test_padding_preserves_all_covered_channels(self):
        pixels = np.zeros((12, 12, 4), dtype=np.uint8)
        covered = np.zeros((12, 12), dtype=bool)
        covered[1, 1] = True
        pixels[1, 1] = [23, 15, 80, 0]
        pad_material_edges((pixels,), covered)
        self.assertEqual(pixels[1, 2].tolist(), [23, 15, 80, 0])
        self.assertEqual(pixels[1, 1].tolist(), [23, 15, 80, 0])
        self.assertFalse(pixels[-1, -1].any())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA tensor path requires a local GPU')
    def test_cuda_tensor_math_matches_cpu_reference(self):
        args = ([[.8, .6, .4, .2, .7, 1], [0, 0, 0, .8, .3, 0]], [[0, 0, 0], [1, 0, 0]], [[1., .5, .5]])
        cpu = bake(*args)
        gpu = bake(*args, device='cuda')
        torch.testing.assert_close(cpu[0], gpu[0].cpu())
        self.assertEqual(cpu[2], gpu[2])


class ExportPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix='spatiala-bake-patch-')
        cls.addClassCleanup(cls.directory.cleanup)
        source = Path(cls.directory.name)
        root = Path(__file__).resolve().parents[1]
        for relative in ['o-voxel/o_voxel/postprocess.py', 'trellis2/pipelines/trellis2_image_to_3d.py']:
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text((root / relative).read_text(encoding='utf-8'), encoding='utf-8', newline='\n')
        result = subprocess.run(['git', '-C', str(source), 'apply', str(root / 'runpod/material-sampling.patch')],
                                env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(source.parent)),
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        exporter = (source / 'o-voxel/o_voxel/postprocess.py').read_text(encoding='utf-8')
        block = exporter[exporter.index('    # Sample straight PBR'):exporter.index('    # --- Texture Post-Processing')]
        definition = ('def execute(attr_volume, coords, attr_layout, grid_size, valid_pos, pos, mask, '
                      'orig_tri_verts, aabb, voxel_size, grid_sample_3d, texture_size, verbose=False, use_tqdm=False):\n'
                      + block + '    return attrs, bake_report\n')
        namespace = {'torch': torch}
        exec(compile(definition, 'patched-exporter', 'exec'), namespace)
        cls.execute = staticmethod(namespace['execute'])

    def invoke(self, point):
        mask = torch.tensor([[True, False], [False, False]])
        positions = torch.tensor(point).repeat(2, 2, 1)
        triangle = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
        with patch.dict(sys.modules, {'material_baking': material_baking}):
            return self.execute(torch.tensor([[0., 0., 0., .5, .5, 1.]]), torch.tensor([[0, 0, 0]]),
                                LAYOUT, torch.tensor([8, 8, 8]), torch.tensor([point]), positions, mask,
                                triangle, torch.tensor([[0., 0., 0.], [8., 8., 8.]]),
                                torch.ones(3), sparse_reference, 2)

    def test_actual_export_block_rejects_unrecoverable_visible_samples(self):
        with self.assertRaisesRegex(RuntimeError, 'unsupported visible texels'):
            self.invoke([6., 6., 6.])

    def test_actual_export_block_accepts_supported_black(self):
        attrs, report = self.invoke([.5, .5, .5])
        self.assertEqual(attrs[0, 0, :3].count_nonzero(), 0)
        self.assertEqual(attrs[0, 0, 5], 1)
        self.assertEqual(report['unresolved'], 0)
