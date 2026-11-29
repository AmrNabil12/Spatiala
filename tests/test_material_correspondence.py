import unittest

import torch

from runpod.material_baking import bake_material_samples
from runpod.material_source import DecodedMaterialSource, closest_barycentrics


LAYOUT = {'base_color': slice(0, 3), 'metallic': slice(3, 4),
          'roughness': slice(4, 5), 'alpha': slice(5, 6)}


def deformed_face_bake(device='cpu', chunk_size=524288):
    # These are FDG voxel identities. Geometry can deform to z=1.5, where
    # the regular kernel gives every z=0 material voxel exactly zero weight.
    coords = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], device=device)
    attrs = torch.tensor([[0., 0., 1., .5, .6, 1.], [0., 0., 0., .5, .6, 0.],
                          [0., 0., 1., .5, .6, 1.], [1., 0., 0., .5, .6, 1.]], device=device)
    source_coords = coords.unsqueeze(0).expand(2, -1, -1)
    # An unrelated red surface and deliberately reordered texture rows must
    # not change the source triangle's interpolated blue material.
    coords = torch.cat((coords, torch.tensor([[0, 0, 2]], device=device)))
    return bake_material_samples(
        attrs.flip(0), coords.flip(0), LAYOUT, grid_size=torch.tensor([8, 8, 8], device=device),
        projected_positions=torch.tensor([[.8, .8, 1.5], [.7, .7, 1.5]], device=device),
        source_voxel_coords=source_coords, source_barycentrics=torch.tensor([[.4, .3, .3], [.6, .2, .2]], device=device),
        aabb_min=torch.zeros(3, device=device), voxel_size=torch.ones(3, device=device), chunk_size=chunk_size)


class MaterialCorrespondenceTests(unittest.TestCase):
    def test_deformed_surface_samples_its_original_voxels_with_correct_opacity(self):
        values, valid, report = deformed_face_bake()
        self.assertTrue(valid.all())
        torch.testing.assert_close(values[:, :3], torch.tensor([[0., 0., 1.], [0., 0., 1.]]))
        torch.testing.assert_close(values[:, 5], torch.tensor([.7, .8]))
        self.assertEqual(report['primary_missing'], 2)
        self.assertEqual(report['source_face_samples'], 2)
        self.assertEqual(report['unresolved'], 0)

    def test_source_material_chunking_is_independent(self):
        first, second = deformed_face_bake(), deformed_face_bake(chunk_size=1)
        torch.testing.assert_close(first[0], second[0])
        self.assertEqual(first[2], second[2])

    def test_all_triangle_regions_have_correct_closest_barycentrics(self):
        triangle = torch.tensor([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
        points = torch.tensor([[.5, .5, 1.], [-1., -1., 0.], [3., 0., 0.], [0., 3., 0.],
                               [1., -1., 0.], [-1., 1., 0.], [2., 2., 0.]])
        expected = torch.tensor([[.5, .25, .25], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                                 [.5, .5, 0.], [.5, 0., .5], [0., .5, .5]])
        torch.testing.assert_close(closest_barycentrics(points, triangle.expand(len(points), -1, -1)), expected)

    def test_thin_float32_faces_avoid_cancelling_gram_determinants(self):
        triangle = torch.tensor([[[.5, .5, .5], [6.5, 6.5, .5], [6.5, 6.500001, .5]]])
        point = torch.tensor([[3.5, 3.5, 1.]])
        torch.testing.assert_close(closest_barycentrics(point, triangle), torch.tensor([[.5, .5, 0.]]))

    def test_reference_filters_only_zero_area_primitives_and_retains_voxel_identity(self):
        vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        faces = torch.tensor([[0, 0, 1], [0, 1, 2], [0, 2, 3]], dtype=torch.int32)
        coords = torch.tensor([[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]])

        class BVH:
            def __init__(self, reference_vertices, reference_faces):
                self.vertices, self.faces = reference_vertices, reference_faces

            def unsigned_distance(self, points, **kwargs):
                return torch.full((len(points),), .25), torch.zeros(len(points), dtype=torch.int64), None

        source = DecodedMaterialSource(vertices, faces, coords, BVH, chunk_size=1)
        self.assertIs(source.vertices, vertices)
        torch.testing.assert_close(source.faces, faces[1:])
        torch.testing.assert_close(faces[0], torch.tensor([0, 0, 1], dtype=torch.int32))
        points, voxel_ids, barycentric = source.project(torch.tensor([[.25, .25, .25]]), chunk_size=1)
        torch.testing.assert_close(points, torch.tensor([[.25, .25, 0.]]))
        torch.testing.assert_close(voxel_ids, coords[faces[1].long()].unsqueeze(0))
        torch.testing.assert_close(barycentric, torch.tensor([[.5, .25, .25]]))

    def test_invalid_source_geometry_is_rejected_before_native_bvh(self):
        vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        coords = torch.zeros(3, 3, dtype=torch.int32)
        def forbidden(*args):
            self.fail('Malformed geometry reached the BVH.')
        with self.assertRaisesRegex(ValueError, 'invalid vertex indices'):
            DecodedMaterialSource(vertices, torch.tensor([[0, 1, 3]]), coords, forbidden)
        vertices[1, 0] = float('nan')
        with self.assertRaisesRegex(RuntimeError, 'decoder produced nonfinite'):
            DecodedMaterialSource(vertices, torch.tensor([[0, 1, 2]]), coords, forbidden)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA requires a local GPU')
    def test_correspondence_on_cuda_matches_cpu(self):
        cpu, gpu = deformed_face_bake(), deformed_face_bake(device='cuda')
        torch.testing.assert_close(cpu[0], gpu[0].cpu())
        self.assertEqual(cpu[2], gpu[2])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA requires a local GPU')
    def test_closest_point_math_on_cuda_matches_cpu(self):
        triangle = torch.tensor([[[.5, .5, .5], [6.5, 6.5, .5], [6.5, 6.500001, .5]]])
        point = torch.tensor([[3.5, 3.5, 1.]])
        torch.testing.assert_close(closest_barycentrics(point, triangle), closest_barycentrics(point.cuda(), triangle.cuda()).cpu())
