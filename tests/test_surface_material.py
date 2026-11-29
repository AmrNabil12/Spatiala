"""Coverage completion follows mesh connectivity, not texture brightness."""
import unittest

import torch

from runpod.material_baking import _seed_surface_vertices, bake_material_samples, complete_material_on_mesh


LAYOUT = {'base_color': slice(0, 3), 'metallic': slice(3, 4),
          'roughness': slice(4, 5), 'alpha': slice(5, 6)}


def complete(vertices, faces, values, supported, targets, weights, device='cpu'):
    return complete_material_on_mesh(
        torch.tensor(vertices, dtype=torch.float32, device=device),
        torch.tensor(faces, dtype=torch.int64, device=device),
        torch.tensor(values, dtype=torch.float32, device=device),
        torch.tensor(supported, dtype=torch.bool, device=device),
        torch.tensor(targets, dtype=torch.int64, device=device),
        torch.tensor(weights, dtype=torch.float32, device=device), LAYOUT)


class SurfaceMaterialTests(unittest.TestCase):
    def test_gap_across_several_faces_has_the_analytic_linear_solution(self):
        # Degenerate index triplets define a chain of real, nonzero-length
        # mesh edges. The unique harmonic solution here is linear in x.
        vertices = [[float(x), 0, 0] for x in range(5)]
        faces = [[i, i + 1, i + 1] for i in range(4)]
        values = [[0., .2, .4, .1, .3, 1.]] + [[0.] * 6] * 3 + [[1., .6, .8, .9, .7, 1.]]
        recovered, good, _, report = complete(vertices, faces, values, [True, False, False, False, True],
                                               [[i, i, i] for i in range(5)], [[1., 0, 0]] * 5)
        t = torch.linspace(0, 1, 5)[:, None]
        expected = torch.tensor(values[:1]) * (1 - t) + torch.tensor(values[-1:]) * t
        torch.testing.assert_close(recovered, expected)
        self.assertTrue(good.all())
        self.assertEqual(report['surface_vertex_missing'], 3)
        self.assertEqual(report['surface_vertex_unanchored'], 0)

    def test_inverse_edge_length_respects_unequal_distances(self):
        recovered, good, _, _ = complete(
            [[0., 0, 0], [1., 0, 0], [4., 0, 0]], [[0, 1, 1], [1, 2, 2]],
            [[0., 0, 0, .2, .5, 1], [0.] * 6, [1., 1, 1, .6, .5, 1]],
            [True, False, True], [[1, 1, 1]], [[1., 0, 0]])
        self.assertTrue(good.all())
        torch.testing.assert_close(recovered[0], torch.tensor([.25, .25, .25, .3, .5, 1.]))

    def test_spatially_close_disconnected_surfaces_do_not_exchange_color(self):
        vertices = [[0., 0, 0], [1., 0, 0], [0., 1, 0],
                    [0., 0, .0001], [1., 0, .0001], [0., 1, .0001]]
        blue = [0., 0, 1., .2, .6, 1.]
        red = [1., 0, 0, .9, .3, 1.]
        recovered, good, _, _ = complete(vertices, [[0, 1, 2], [3, 4, 5]],
            [blue, [0.] * 6, [0.] * 6, red, [0.] * 6, [0.] * 6],
            [True, False, False, True, False, False], [[0, 1, 2], [3, 4, 5]], [[1/3] * 3] * 2)
        self.assertTrue(good.all())
        torch.testing.assert_close(recovered, torch.tensor([blue, red]))

    def test_unanchored_component_stays_unsupported_even_next_to_supported_mesh(self):
        recovered, good, _, report = complete(
            [[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, .0001], [1., 0, .0001], [0., 1, .0001]],
            [[0, 1, 2], [3, 4, 5]], [[0., 0, 1., .2, .6, 1.]] + [[0.] * 6] * 5,
            [True, False, False, False, False, False], [[0, 1, 2], [3, 4, 5]], [[1/3] * 3] * 2)
        self.assertEqual(good.tolist(), [True, False])
        self.assertEqual(report['surface_vertex_unanchored'], 3)
        self.assertEqual(recovered[1].count_nonzero(), 0)

    def test_supported_black_boundary_is_kept_exactly(self):
        black, white = [0., 0, 0, .2, .3, 1.], [1., 1, 1, .6, .7, 1.]
        recovered, good, _, _ = complete([[0., 0, 0], [1., 0, 0], [2., 0, 0]], [[0, 1, 1], [1, 2, 2]],
            [black, [0.] * 6, white], [True, False, True],
            [[0, 0, 0], [1, 1, 1], [2, 2, 2]], [[1., 0, 0]] * 3)
        self.assertTrue(good.all())
        torch.testing.assert_close(recovered[[0, 2]], torch.tensor([black, white]), rtol=0, atol=0)
        torch.testing.assert_close(recovered[1], torch.tensor([.5, .5, .5, .4, .5, 1.]))

    def test_transparent_black_boundary_does_not_stain_visible_color(self):
        blue, transparent = [0., 0, 1., .2, .3, 1.], [0., 0, 0, .6, .7, 0.]
        recovered, good, _, _ = complete([[0., 0, 0], [1., 0, 0], [2., 0, 0]], [[0, 1, 1], [1, 2, 2]],
            [blue, [0.] * 6, transparent], [True, False, True], [[1, 1, 1]], [[1., 0, 0]])
        self.assertTrue(good.all())
        torch.testing.assert_close(recovered[0], torch.tensor([0., 0, 1., .4, .5, .5]))

    def test_fully_transparent_color_survives_completion(self):
        color = [.2, .4, .6, .2, .3, 0.]
        recovered, good, _, _ = complete([[0., 0, 0], [1., 0, 0], [0., 1, 0]], [[0, 1, 2]],
            [color, [0.] * 6, [0.] * 6], [True, False, False], [[0, 1, 2]], [[1/3] * 3])
        self.assertTrue(good.all())
        torch.testing.assert_close(recovered[0], torch.tensor(color))

    def test_zero_length_edges_do_not_link_coincident_components(self):
        _, good, _, report = complete([[0., 0, 0], [0., 0, 0]], [[0, 1, 1]],
            [[1., 0, 0, .2, .3, 1.], [0.] * 6], [True, False], [[1, 1, 1]], [[1., 0, 0]])
        self.assertFalse(good.any())
        self.assertEqual(report['surface_vertex_unanchored'], 1)

    def test_barycentric_target_outside_surface_is_not_reconstructed(self):
        _, good, _, _ = complete([[0., 0, 0], [1., 0, 0], [0., 1, 0]], [[0, 1, 2]],
            [[.2, .4, .6, .2, .3, 1.]] * 3, [True] * 3, [[0, 1, 2]], [[2., -.5, -.5]])
        self.assertFalse(good.any())

    def test_material_baker_completes_remaining_samples_and_preserves_supported_texels(self):
        color = torch.tensor([[.2, .4, .6, .2, .3, 1.]])
        vertices = torch.tensor([[.5, .5, .5], [6.5, .5, .5], [.5, 6.5, .5]])
        faces = torch.tensor([[0, 1, 2]])
        calls = []

        def context(missing):
            calls.append(missing.tolist())
            def observations(vertex_valid, texel_valid):
                return torch.tensor([0]), faces, torch.tensor([[1., 0, 0]])
            return vertices, vertices, faces, faces, torch.full((1, 3), 1/3), observations

        positions = torch.tensor([[.5, .5, .5], [2.5, 2.5, .5]])
        values, good, report = bake_material_samples(color, torch.tensor([[0, 0, 0]]), LAYOUT,
            grid_size=torch.tensor([8, 8, 8]), projected_positions=positions, surface_positions=positions,
            source_triangles=vertices.unsqueeze(0).expand(2, -1, -1),
            source_barycentrics=torch.tensor([[1., 0, 0], [1/3, 1/3, 1/3]]),
            aabb_min=torch.zeros(3), voxel_size=torch.ones(3), surface_context=context)
        self.assertEqual(calls, [[1]])
        self.assertTrue(good.all())
        torch.testing.assert_close(values, color.expand(2, -1))
        self.assertEqual(report['surface_graph_recovered'], 1)
        self.assertEqual(report['surface_vertex_missing'], 2)
        self.assertEqual(report['surface_vertex_unanchored'], 0)
        self.assertEqual(report['unresolved'], 0)

    def test_fully_supported_bake_does_not_request_surface_graph(self):
        def context(missing):
            self.fail('No surface graph should be requested for supported samples.')

        positions = torch.tensor([[.5, .5, .5]])
        _, valid, report = bake_material_samples(torch.tensor([[0., 0, 0, .2, .3, 1.]]),
            torch.tensor([[0, 0, 0]]), LAYOUT, grid_size=torch.tensor([8, 8, 8]),
            projected_positions=positions, surface_positions=positions,
            source_triangles=torch.zeros(1, 3, 3), source_barycentrics=torch.tensor([[1., 0, 0]]),
            aabb_min=torch.zeros(3), voxel_size=torch.ones(3), surface_context=context)
        self.assertTrue(valid.all())
        self.assertEqual(report['surface_graph_recovered'], 0)

    def test_supported_texels_seed_vertices_when_only_face_interiors_have_material(self):
        vertices = torch.tensor([[.5, .5, .5], [6.5, .5, .5], [.5, 6.5, .5]])
        faces = torch.tensor([[0, 1, 2]])
        # Only the centroid has voxel support. All three vertices are missing.
        positions = torch.tensor([[2.5, 2.5, .5], [1.5, 1.5, .5]])

        def context(missing):
            def observations(vertex_valid, texel_valid):
                return torch.tensor([0]), faces, torch.full((1, 3), 1/3)
            return vertices, vertices, faces, faces, torch.tensor([[2/3, 1/6, 1/6]]), observations

        color = torch.tensor([[.2, .4, .6, .2, .3, 1.]])
        values, good, report = bake_material_samples(color, torch.tensor([[2, 2, 0]]), LAYOUT,
            grid_size=torch.tensor([8, 8, 8]), projected_positions=positions, surface_positions=positions,
            source_triangles=vertices.unsqueeze(0).expand(2, -1, -1),
            source_barycentrics=torch.tensor([[1/3, 1/3, 1/3], [2/3, 1/6, 1/6]]),
            aabb_min=torch.zeros(3), voxel_size=torch.ones(3), surface_context=context)
        self.assertTrue(good.all())
        torch.testing.assert_close(values, color.expand(2, -1))
        self.assertEqual(report['surface_vertex_seeded'], 3)
        self.assertEqual(report['unresolved'], 0)

    def test_vertex_seeding_preserves_known_values_and_opacity_aware_color(self):
        color = torch.tensor([[0., 0, 1., .2, .3, 1.], [0., 0, 0, .6, .7, 0.]])
        values = torch.tensor([[0., 0, 0, .9, .8, 1.], [0.] * 6])
        supported = torch.tensor([True, False])
        count = _seed_surface_vertices(values, supported, color, torch.tensor([[0, 1, 1], [0, 1, 1]]),
            torch.tensor([[.5, .25, .25], [.5, .25, .25]]), LAYOUT)
        self.assertEqual(count, 1)
        self.assertTrue(supported.all())
        torch.testing.assert_close(values[0], torch.tensor([0., 0, 0, .9, .8, 1.]))
        torch.testing.assert_close(values[1], torch.tensor([0., 0, 1., .4, .5, .5]))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA tensor path requires a local GPU')
    def test_cuda_completion_matches_cpu(self):
        args = ([[0., 0, 0], [1., 0, 0], [2., 0, 0]], [[0, 1, 1], [1, 2, 2]],
                [[0., 0, 1., .2, .3, 1.], [0.] * 6, [0., 0, 0, .6, .7, 0.]],
                [True, False, True], [[1, 1, 1]], [[1., 0, 0]])
        cpu, gpu = complete(*args), complete(*args, device='cuda')
        torch.testing.assert_close(cpu[0], gpu[0].cpu())
        self.assertEqual(cpu[1].tolist(), gpu[1].tolist())
        self.assertEqual(cpu[3], gpu[3])
