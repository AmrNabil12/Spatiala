import ast
import itertools
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from runpod.material_baking import SparseMaterialGrid, bake_material_samples, pad_material_edges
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


def bake(attrs, coords, points, *, surface=None, device='cpu', chunk_size=524288, triangles=None):
    positions = torch.tensor(points, dtype=torch.float32, device=device).reshape(-1, 3)
    triangles = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]] if triangles is None else triangles, device=device)
    # Test fixture only: production obtains these coordinates from the BVH.
    matrix = torch.cat((triangles.double().T, torch.ones(1, 3, device=device)), dim=0)
    target = torch.cat((positions.double(), torch.ones(len(positions), 1, device=device)), dim=1)
    barycentrics = (torch.linalg.pinv(matrix) @ target.T).T.float()
    return bake_material_samples(
        torch.tensor(attrs, dtype=torch.float32, device=device),
        torch.tensor(coords, dtype=torch.int32, device=device), LAYOUT,
        grid_size=torch.tensor([8, 8, 8], device=device), projected_positions=positions,
        surface_positions=positions if surface is None else torch.tensor(surface, dtype=torch.float32, device=device),
        source_triangles=triangles.unsqueeze(0).expand(len(positions), -1, -1),
        source_barycentrics=barycentrics,
        aabb_min=torch.zeros(3, device=device), voxel_size=torch.ones(3, device=device),
        chunk_size=chunk_size,
    )


class MaterialBakingTests(unittest.TestCase):
    def test_missing_face_interior_is_reconstructed_from_its_supported_corners(self):
        attrs = [[1., 0., 0., .5, .5, 1.], [0., 1., 0., .5, .5, 1.], [0., 0., 1., .5, .5, 1.]]
        triangle = [[.5, .5, .5], [6.5, .5, .5], [.5, 6.5, .5]]
        values, valid, report = bake(attrs, [[0, 0, 0], [6, 0, 0], [0, 6, 0]],
                                    [[2.5, 2.5, .5]], triangles=triangle)
        self.assertTrue(valid.all())
        torch.testing.assert_close(values[0, :3], torch.tensor([1/3, 1/3, 1/3]))
        self.assertEqual(report['primary_missing'], 1)
        self.assertEqual(report['triangle_recovered'], 1)
        self.assertEqual(report['unresolved'], 0)

    def test_face_recovery_does_not_borrow_a_nearby_parallel_surfaces_color(self):
        blue, red = [0., 0., 1., .5, .5, 1.], [1., 0., 0., .5, .5, 1.]
        triangle = [[.5, .5, .5], [6.5, .5, .5], [.5, 6.5, .5]]
        values, valid, report = bake([blue, blue, blue, red],
                                    [[0, 0, 0], [6, 0, 0], [0, 6, 0], [2, 2, 1]],
                                    [[2.5, 2.5, .5]], triangles=triangle)
        self.assertTrue(valid.all())
        torch.testing.assert_close(values[0, :3], torch.tensor([0., 0., 1.]))
        self.assertEqual(report['triangle_recovered'], 1)
        self.assertEqual(report['normal_recovered'], 0)

    def test_source_face_color_interpolation_respects_opacity(self):
        blue, transparent = [0., 0., 1., .5, .5, 1.], [0., 0., 0., .5, .5, 0.]
        triangle = [[.5, .5, .5], [6.5, .5, .5], [.5, 6.5, .5]]
        values, valid, report = bake([blue, transparent, blue], [[0, 0, 0], [6, 0, 0], [0, 6, 0]],
                                    [[2.5, 2.5, .5]], triangles=triangle)
        self.assertTrue(valid.all())
        torch.testing.assert_close(values[0, :3], torch.tensor([0., 0., 1.]))
        torch.testing.assert_close(values[0, 5], torch.tensor(2/3))
        self.assertEqual(report['opacity_reweighted'], 1)

    def test_supported_face_midpoints_can_reconstruct_when_a_corner_has_no_data(self):
        attrs = [[.2, .3, .4, .5, .6, 1.]] * 4
        triangle = [[.5, .5, .5], [6.5, .5, .5], [.5, 6.5, .5]]
        values, valid, report = bake(attrs, [[0, 0, 0], [6, 0, 0], [3, 3, 0], [0, 3, 0]],
                                    [[2.5, 2.5, .5]], triangles=triangle)
        self.assertTrue(valid.all())
        torch.testing.assert_close(values[0], torch.tensor(attrs[0]))
        self.assertEqual(report['triangle_recovered'], 1)

    def test_source_face_reconstruction_does_not_extrapolate_outside_the_face(self):
        triangle = [[.5, .5, .5], [6.5, .5, .5], [.5, 6.5, .5]]
        _, valid, report = bake([[.2, .3, .4, .5, .6, 1.]] * 3,
                               [[0, 0, 0], [6, 0, 0], [0, 6, 0]],
                               [[6.5, 6.5, .5]], triangles=triangle)
        self.assertFalse(valid.any())
        self.assertEqual(report['triangle_recovered'], 0)

    def test_tiny_source_triangles_with_anisotropic_voxels(self):
        scale = torch.tensor([1/1536, 1/768, 1/512])
        origin = torch.tensor([-.5, .125, .2])
        triangle = origin + torch.tensor([[.5, .5, .5], [6.5, .5, .5], [.5, 6.5, .5]]) * scale
        point = (origin + torch.tensor([[2.5, 2.5, .5]]) * scale)
        values, valid, report = bake_material_samples(
            torch.tensor([[.2, .3, .4, .5, .6, 1.]] * 3),
            torch.tensor([[0, 0, 0], [6, 0, 0], [0, 6, 0]]), LAYOUT,
            grid_size=torch.tensor([8, 8, 8]), projected_positions=point, surface_positions=point,
            source_triangles=triangle.unsqueeze(0), source_barycentrics=torch.full((1, 3), 1/3),
            aabb_min=origin, voxel_size=scale)
        self.assertTrue(valid.all())
        torch.testing.assert_close(values[0], torch.tensor([.2, .3, .4, .5, .6, 1.]))
        self.assertEqual(report['triangle_recovered'], 1)

    def test_clamping_is_reported_separately_from_missing_support(self):
        _, valid, report = bake([[1.0001, -.0001, .4, .5, .6, 1.]], [[0, 0, 0]], [[.5, .5, .5]])
        self.assertTrue(valid.all())
        self.assertEqual(report['clamped_voxels'], 1)
        self.assertEqual(report['total_voxels'], 1)
        self.assertEqual(report['unresolved'], 0)
        self.assertGreater(report['source_channel_max'][0], 1)

    def test_thin_source_face_uses_original_bvh_barycentrics(self):
        triangle = torch.tensor([[[.5, .5, .5], [6.5, 6.5, .5], [6.5, 6.500001, .5]]])
        barycentric = torch.tensor([[.25, .25, .5]])
        point = (triangle * barycentric[..., None]).sum(1)
        values, valid, report = bake_material_samples(
            torch.tensor([[0., 0., 1., .5, .6, 1.]] * 2),
            torch.tensor([[0, 0, 0], [6, 6, 0]]), LAYOUT,
            grid_size=torch.tensor([8, 8, 8]), projected_positions=point, surface_positions=point,
            source_triangles=triangle, source_barycentrics=barycentric,
            aabb_min=torch.zeros(3), voxel_size=torch.ones(3))
        self.assertTrue(valid.all())
        torch.testing.assert_close(values[0], torch.tensor([0., 0., 1., .5, .6, 1.]))
        self.assertEqual(report['triangle_recovered'], 1)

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
        self.assertEqual(report['covered_texels'], 1)
        self.assertEqual(report['unsupported_examples']['projected_grid'], [[6., 6., 6.]])

    def test_nonfinite_source_voxel_does_not_contaminate_valid_neighbor(self):
        values, valid, report = bake([[.8, .6, .4, .2, .7, 1], [float('nan'), 0, 0, 0, 0, 1]],
                                    [[0, 0, 0], [1, 0, 0]], [[1., .5, .5]])
        torch.testing.assert_close(values[0], torch.tensor([.8, .6, .4, .2, .7, 1]))
        self.assertTrue(valid.all())
        self.assertEqual(report['nonfinite_voxels'], 1)

    def test_nonfinite_query_is_not_sampled(self):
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

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA tensor path requires a local GPU')
    def test_source_triangle_recovery_on_cuda_matches_cpu(self):
        args = ([[1., 0., 0., .5, .5, 1.], [0., 1., 0., .5, .5, 1.], [0., 0., 1., .5, .5, 1.]],
                [[0, 0, 0], [6, 0, 0], [0, 6, 0]], [[2.5, 2.5, .5]])
        triangle = [[.5, .5, .5], [6.5, .5, .5], [.5, 6.5, .5]]
        cpu, gpu = bake(*args, triangles=triangle), bake(*args, triangles=triangle, device='cuda')
        torch.testing.assert_close(cpu[0], gpu[0].cpu())
        self.assertEqual(cpu[2], gpu[2])


class SparseMaterialGridTests(unittest.TestCase):
    def test_sparse_lookup_matches_independent_eight_corner_reference(self):
        generator = torch.Generator().manual_seed(42)
        keys = torch.randperm(8**3, generator=generator)[:120]
        coords = torch.stack((keys // 64, keys // 8 % 8, keys % 8), dim=1)
        features = torch.rand(120, 10, generator=generator)
        points = torch.rand(150, 3, generator=generator) * 10 - 1
        sampler = SparseMaterialGrid(features, coords, torch.tensor([8, 8, 8]))
        actual = sampler.sample(points, 31)
        expected = sparse_reference(features, torch.cat((torch.zeros(120, 1, dtype=torch.int64), coords), dim=1),
                                    shape=torch.Size([1, 10, 8, 8, 8]), grid=points.unsqueeze(0), mode='trilinear')[0]
        torch.testing.assert_close(actual, expected)

    def test_1536_grid_keys_above_signed_32_bit_range(self):
        sampler = SparseMaterialGrid(torch.tensor([[.2], [.8]]),
                                     torch.tensor([[0, 0, 0], [1535, 1535, 1535]]),
                                     torch.tensor([1536, 1536, 1536]))
        self.assertEqual(sampler.keys.dtype, torch.int64)
        self.assertGreater(sampler.keys[-1].item(), 2**31)
        torch.testing.assert_close(sampler.sample(torch.tensor([[.5, .5, .5], [1535.5, 1535.5, 1535.5]]), 1),
                                   torch.tensor([[.2], [.8]]))

    def test_outside_neighbors_do_not_alias_inside_grid_keys(self):
        sampler = SparseMaterialGrid(torch.tensor([[.7]]), torch.tensor([[1, 0, 0]]), torch.tensor([8, 8, 8]))
        self.assertEqual(sampler.sample(torch.tensor([[.5, 8.5, .5]]), 1).item(), 0)

    def test_outside_source_coordinates_are_excluded(self):
        sampler = SparseMaterialGrid(torch.tensor([[.2], [.7]]), torch.tensor([[0, 0, 0], [0, 8, 0]]),
                                     torch.tensor([8, 8, 8]))
        self.assertEqual(sampler.out_of_bounds, 1)
        torch.testing.assert_close(sampler.sample(torch.tensor([[.5, .5, .5]]), 1), torch.tensor([[.2]]))

    def test_duplicate_source_coordinates_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, 'unique'):
            SparseMaterialGrid(torch.tensor([[.2], [.7]]), torch.tensor([[0, 0, 0], [0, 0, 0]]), torch.tensor([8, 8, 8]))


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
        cls.exporter = exporter
        cls.pipeline_source = (source / 'trellis2/pipelines/trellis2_image_to_3d.py').read_text(encoding='utf-8')
        block = exporter[exporter.index('    # Sample straight PBR'):exporter.index('    # --- Texture Post-Processing')]
        definition = ('def execute(attr_volume, coords, attr_layout, grid_size, valid_pos, pos, mask, '
                      'orig_tri_verts, uvw, aabb, voxel_size, texture_size, verbose=False, use_tqdm=False):\n'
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
                                triangle, torch.tensor([[1 - point[0] - point[1], point[0], point[1]]]),
                                torch.tensor([[0., 0., 0.], [8., 8., 8.]]),
                                torch.ones(3), 2)

    def test_actual_export_block_rejects_unrecoverable_visible_samples(self):
        with self.assertRaisesRegex(RuntimeError, 'unsupported visible texels'):
            self.invoke([6., 6., 6.])

    def test_actual_export_block_accepts_supported_black(self):
        attrs, report = self.invoke([.5, .5, .5])
        self.assertEqual(attrs[0, 0, :3].count_nonzero(), 0)
        self.assertEqual(attrs[0, 0, 5], 1)
        self.assertEqual(report['unresolved'], 0)

    def test_actual_export_block_accepts_reconstructed_source_face_material(self):
        mask = torch.tensor([[True, False], [False, False]])
        point = torch.tensor([[2.5, 2.5, .5]])
        triangle = torch.tensor([[[.5, .5, .5], [6.5, .5, .5], [.5, 6.5, .5]]])
        attrs = torch.tensor([[1., 0, 0, .5, .5, 1], [0, 1., 0, .5, .5, 1], [0, 0, 1., .5, .5, 1]])
        with patch.dict(sys.modules, {'material_baking': material_baking}):
            baked, report = self.execute(attrs, torch.tensor([[0, 0, 0], [6, 0, 0], [0, 6, 0]]), LAYOUT,
                                         torch.tensor([8, 8, 8]), point, point.repeat(2, 2, 1), mask,
                                         triangle, torch.full((1, 3), 1/3),
                                         torch.tensor([[0., 0., 0.], [8., 8., 8.]]), torch.ones(3), 2)
        torch.testing.assert_close(baked[0, 0, :3], torch.tensor([1/3, 1/3, 1/3]))
        self.assertEqual(report['triangle_recovered'], 1)
        self.assertEqual(report['unresolved'], 0)

    def test_material_projection_uses_the_source_before_cap_faces_are_created(self):
        vertices = torch.tensor([[0., 0, 0], [1., 0, 0], [0., 1, 0]])
        faces = torch.tensor([[0, 1, 2]])
        capped_vertices = torch.cat((vertices, vertices + torch.tensor([2., 0, 0])))
        capped_faces = torch.cat((faces, faces + 3))

        class Mesh:
            def init(self, *args):
                pass

            def fill_holes(self, **kwargs):
                self.num_vertices, self.num_faces = 6, 2

            def read(self):
                return capped_vertices, capped_faces

        class BVH:
            def __init__(self, source_vertices, source_faces):
                self.vertices, self.faces = source_vertices, source_faces

            def unsigned_distance(self, points, **kwargs):
                # For this fixture, the cap center projects to B=(1,0,0) on
                # the source. A BVH containing the synthetic cap chooses it.
                face = 0 if len(self.faces) == 1 else 1
                weights = [0., 1., 0.] if face == 0 else [1/3] * 3
                return None, torch.tensor([face]), torch.tensor([weights])

        start = self.exporter.index('    # Initialize CUDA mesh handler')
        end = self.exporter.index('    if use_tqdm:\n        pbar.set_description("Cleaning mesh")')
        definition = ('def prepare(vertices, faces, cumesh, verbose=False, use_tqdm=False):\n'
                      + self.exporter[start:end]
                      + '    return material_vertices, material_faces, material_bvh, vertices, faces, bvh\n')
        namespace = {'torch': torch}
        exec(compile(definition, 'prepare-reference', 'exec'), namespace)
        source_vertices, source_faces, source_bvh, output_vertices, output_faces, geometry_bvh = namespace['prepare'](
            vertices, faces, SimpleNamespace(CuMesh=Mesh, cuBVH=BVH))
        self.assertEqual(len(source_bvh.faces), 1)
        self.assertEqual(len(geometry_bvh.faces), 2)
        self.assertIs(source_vertices, vertices)
        self.assertIs(source_faces, faces)
        start = self.exporter.index('    # Map these positions back')
        end = self.exporter.index('    # Sample straight PBR')
        definition = ('def project(valid_pos, material_bvh, material_vertices, material_faces, bvh, vertices, faces):\n'
                      + self.exporter[start:end] + '    return valid_pos\n')
        exec(compile(definition, 'project-material', 'exec'), namespace)
        projected = namespace['project'](torch.tensor([[7/3, 1/3, 0.]]), source_bvh, source_vertices,
                                        source_faces, geometry_bvh, output_vertices, output_faces)
        torch.testing.assert_close(projected, torch.tensor([[1., 0., 0.]]))

    def test_decoder_retains_uncapped_material_source_until_export(self):
        tree = ast.parse(self.pipeline_source)
        pipeline = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                        and node.name == 'Trellis2ImageTo3DPipeline')
        decoder = next(node for node in pipeline.body if isinstance(node, ast.FunctionDef) and node.name == 'decode_latent')

        class Output:
            def __init__(self, vertices, faces, **kwargs):
                self.vertices, self.faces = vertices, faces
                self.__dict__.update(kwargs)

        mesh = SimpleNamespace(vertices=torch.zeros(3, 3), faces=torch.tensor([[0, 1, 2]]))
        mesh.fill_holes = lambda: self.fail('Hole filling must wait until the material reference is retained.')
        voxel = SimpleNamespace(coords=torch.zeros(1, 4, dtype=torch.int32), feats=torch.ones(1, 6),
                                shape=torch.Size([1, 6]), spatial_shape=torch.Size([1, 1, 1]))
        engine = SimpleNamespace(decode_shape_slat=lambda *args: ([mesh], []),
                                 decode_tex_slat=lambda *args: [voxel], pbr_attr_layout=LAYOUT)
        namespace = dict(torch=torch, SparseTensor=object, List=list, MeshWithVoxel=Output)
        exec(compile(ast.Module(body=[decoder], type_ignores=[]), 'patched-decoder', 'exec'), namespace)
        output = namespace['decode_latent'](engine, None, None, 1536)
        self.assertIs(output[0].vertices, mesh.vertices)
        self.assertIs(output[0].faces, mesh.faces)
        self.assertIs(output[0].attrs, voxel.feats)
