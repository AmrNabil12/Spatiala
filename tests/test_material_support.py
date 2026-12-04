import unittest
import importlib.util

import torch

try:
    from runpod.material_support import _nearest_local, _nearest_occupied, _retry_surface, sample_surface_material
except ModuleNotFoundError as error:
    if error.name not in {"runpod", "runpod.material_support"}:
        raise
    from material_support import _nearest_local, _nearest_occupied, _retry_surface, sample_surface_material


class LocalSupportTests(unittest.TestCase):
    def test_lookup_ranks_occupied_centers_and_limits_distance(self):
        xyz = torch.tensor([[3, 0, 0], [1, 1, 0]], dtype=torch.int32)

        def lookup(points):
            matches = (points[..., None, :] == xyz).all(-1)
            return torch.where(matches.any(-1), matches.int().argmax(-1), -1)

        points = torch.tensor([[1.6, 0.6, 0.5], [6.5, 0.5, 0.5], [8.5, 0.5, 0.5]])
        self.assertEqual(_nearest_local(points, lookup).tolist(), [1, 0, -1])

    def test_four_local_misses_match_exhaustive_voxel_centers(self):
        coords = torch.tensor([[1500, 100, 1200], [1480, 106, 1200], [1490, 130, 1200]],
                              dtype=torch.int32)
        points = torch.tensor([[1488.25, 100., 1200.5], [1483., 125., 1200.5],
                               [1520., 99., 1200.], [1450., 110., 1201.]])
        expected = torch.linalg.vector_norm(points.double()[:, None] - (coords.double() + .5), dim=2)
        dist, idx = expected.min(1)
        self.assertTrue((dist > 4).all())
        actual, distances = _nearest_occupied(points, coords)
        torch.testing.assert_close(actual, idx)
        torch.testing.assert_close(distances, dist.float())

    def test_nearest_across_tiles_and_tie_break(self):
        coords = torch.zeros((65538, 3), dtype=torch.int32)
        coords[65535:, 0] = torch.tensor([9, 10, 11])
        points = torch.tensor([[10., .5, .5], [11.5, .5, .5]]).repeat(17, 1)
        rows, distances = _nearest_occupied(points, coords)
        self.assertEqual(rows.tolist(), [65535, 65537] * 17)
        self.assertEqual(distances.tolist(), [.5, 0.] * 17)

    def test_retry_respects_occupancy_and_valid_black(self):
        features = torch.tensor([[0., 0.], [1., 0.5]])
        def lookup(xyz):
            present = (xyz[..., 1:] == 0).all(-1) & (xyz[..., 0] >= 0) & (xyz[..., 0] < 2)
            return torch.where(present, xyz[..., 0], -1)
        samples, valid = _retry_surface(torch.tensor([[0.5, 0.5, 0.5], [0.75, 0.5, 0.5],
                                                     [3.5, 0.5, 0.5]]), features, lookup)
        self.assertEqual(valid.tolist(), [True, True, False])
        self.assertEqual(samples.tolist(), [[0., 0.], [0.25, 0.125], [0., 0.]])

    @unittest.skipUnless(torch.cuda.is_available(), "requires native worker GPU")
    def test_native_support_and_unmodified_positive_weights(self):
        if importlib.util.find_spec('flex_gemm') is None:
            self.skipTest('requires native FlexGEMM worker')
        from flex_gemm.ops.grid_sample import grid_sample_3d

        coords = torch.tensor([[2, 2, 2], [3, 2, 2]], dtype=torch.int32, device='cuda')
        values = torch.tensor([[0.0] * 6, [1.0, 0.75, 0.5, 0.3, 0.2, 1.0]], device='cuda')
        grid = torch.tensor([16]*3, device='cuda')
        points = torch.tensor([[2.5, 2.5, 2.5], [2.75, 2.5, 2.5], [4.5, 2.5, 2.5],
                               [14.5, 2.5, 2.5], [float('nan'), 0, 0]], device='cuda')
        surface = points.clone()
        surface[3:] = points[2]
        actual = sample_surface_material(values, coords, grid, points, surface)
        stock = grid_sample_3d(values, torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1),
                               torch.Size([1, 6, 16, 16, 16]), points[None, :2], mode='trilinear')
        self.assertTrue(torch.equal(actual[:2], stock.reshape(2, 6)))
        self.assertTrue(torch.equal(actual[2:], values[1:].expand(3, -1)))
        # Both anchors miss the four-voxel radius. The first query is nearer to the
        # colored voxel via projection, the second to the black voxel via the displayed mesh.
        projected = torch.tensor([[10., 2.5, 2.5], [15., 2.5, 2.5]], device='cuda')
        displayed = torch.tensor([[15., 2.5, 2.5], [-3., 2.5, 2.5]], device='cuda')
        far = sample_surface_material(values, coords, grid, projected, displayed)
        self.assertTrue(torch.equal(far, values.flip(0)))
