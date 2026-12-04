"""Recover covered UV samples that have no sparse material interpolation support."""
import torch


def _nearest_local(queries, lookup, radius=4):
    """Return the nearest occupied voxel center within radius, or -1 on a miss."""
    axis = torch.arange(-radius, radius + 1, device=queries.device, dtype=torch.int32)
    offsets = torch.cartesian_prod(axis, axis, axis)
    result = torch.empty(len(queries), dtype=torch.int64, device=queries.device)
    for start in range(0, len(queries), 512):
        q = queries[start:start + 512]
        xyz = q.floor().int()[:, None, :] + offsets
        rows = lookup(xyz)
        distance = ((xyz + 0.5 - q[:, None, :]) ** 2).sum(-1)
        distance.masked_fill_(rows < 0, torch.inf)
        best, index = distance.min(dim=1)
        nearest = rows.gather(1, index[:, None]).flatten()
        result[start:start + len(q)] = torch.where(best <= radius ** 2, nearest, -1)
    return result


def _retry_surface(queries, features, lookup):
    axis = torch.arange(2, dtype=torch.int32, device=queries.device)
    xyz = (queries - 0.5).floor().int()[:, None, :] + torch.cartesian_prod(axis, axis, axis)
    rows = lookup(xyz)
    weights = (1 - (xyz + 0.5 - queries[:, None, :]).abs()).clamp_min(0).prod(-1)
    weights.masked_fill_(rows < 0, 0)
    mass = weights.sum(1, keepdim=True)
    weights = weights / mass.clamp_min(1e-12)
    samples = features[rows.clamp_min(0).long()].float()
    samples.masked_fill_((weights == 0)[:, :, None], 0)
    return (samples * weights[:, :, None]).sum(1), mass[:, 0] > 0


@torch.no_grad()
def sample_surface_material(features, coords, grid_size, projected, surface):
    from flex_gemm import kernels
    from flex_gemm.ops import grid_sample, utils

    if not len(coords) or not torch.isfinite(surface).all():
        raise ValueError("Material bake needs finite mesh positions and decoded voxels")
    dims = grid_size.tolist()
    table = utils.init_hashmap(torch.Size([1, features.shape[1], *dims]),
                               int(grid_sample.HASHMAP_RATIO * len(coords)), coords.device)
    batch_coords = torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=-1).int().contiguous()
    finite = torch.isfinite(projected).all(dim=1)
    points = torch.where(finite[:, None], projected, surface).float().contiguous()
    # Use the same neighbor map, normalization, and feature reduction as FlexGEMM.
    # Retain interpolation weights long enough to distinguish a miss from valid black.
    indices, weights = kernels.cuda.hashmap_build_grid_sample_3d_trilinear_neighbor_map_weight(
        *table, batch_coords, points[None], *dims)
    weights = weights.reshape(-1, 8)
    values = kernels.triton.indice_weighed_sum_fwd(features, indices.reshape(-1, 8), weights)
    missing = weights.sum(-1) == 0
    del indices, weights, batch_coords

    def lookup(xyz):
        flat = xyz.reshape(-1, 3)
        keys = torch.cat((torch.zeros_like(flat[:, :1]), flat), dim=1).int().contiguous()
        return kernels.cuda.hashmap_lookup_3d(*table, keys, *dims).int().reshape(xyz.shape[:-1])

    misses = int(missing.sum())
    display_interpolated = 0
    if misses:
        missing_rows = missing.nonzero().flatten()
        recovered, supported = _retry_surface(surface[missing], features, lookup)
        values[missing_rows[supported]] = recovered[supported].to(values.dtype)
        display_interpolated = int(supported.sum())
        remaining_rows = missing_rows[~supported]
        if len(remaining_rows):
            rows = _nearest_local(points[remaining_rows], lookup)
            retry = rows < 0
            if retry.any():
                rows[retry] = _nearest_local(surface[remaining_rows[retry]], lookup)
            remaining = int((rows < 0).sum())
            if remaining:
                raise ValueError(f"Material bake: {remaining}/{misses} unsupported texels have no "
                                 "decoded donor within four voxels of either surface position")
            values[remaining_rows] = features[rows.long()].to(values.dtype)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite decoded material reached the bake; inspect texture decoder output")
    quantized_zero = (values < 1 / 255).all(dim=1)
    print(f"Material support: covered={len(values)} invalid_projection={int((~finite).sum())} "
          f"unsupported={misses} display_interpolated={display_interpolated} nearest_voxel={misses - display_interpolated} unresolved=0 "
          f"supported_zero_pbr={int((quantized_zero & ~missing).sum())}", flush=True)
    return values
