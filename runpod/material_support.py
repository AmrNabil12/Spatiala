"""Recover covered UV samples that have no sparse material interpolation support."""
import torch

# Diagnostic observer installed only for one serialized queue job.
_DIAGNOSTIC = None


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


def _nearest_occupied(queries, coords):
    """Streaming nearest voxel center for the rare queries missed by the local hash search."""
    # Direct distances avoid subtracting large, almost equal squared norms at resolution 1536.
    # Each float32 distance tile is at most 8 MiB, independent of mesh size.
    best = torch.full((len(queries),), torch.inf, device=coords.device, dtype=torch.float32)
    rows = torch.full((len(queries),), -1, device=coords.device, dtype=torch.int64)
    for start in range(0, len(coords), 65536):
        centers = coords[start:start + 65536].float() + 0.5
        for first in range(0, len(queries), 32):
            part = slice(first, first + 32)
            distances = torch.cdist(queries[part].float(), centers,
                                    compute_mode="donot_use_mm_for_euclid_dist")
            distance, index = distances.min(dim=1)
            better = distance < best[part]
            rows[part] = torch.where(better, index + start, rows[part])
            best[part] = torch.minimum(distance, best[part])
    return rows, best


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
    observer = _DIAGNOSTIC
    if observer is not None:
        observer.initial(projected, surface, finite, missing, values)

    def lookup(xyz):
        flat = xyz.reshape(-1, 3)
        keys = torch.cat((torch.zeros_like(flat[:, :1]), flat), dim=1).int().contiguous()
        return kernels.cuda.hashmap_lookup_3d(*table, keys, *dims).int().reshape(xyz.shape[:-1])

    misses = int(missing.sum())
    display_interpolated = 0
    outside_radius = 0
    if misses:
        missing_rows = missing.nonzero().flatten()
        recovered, supported = _retry_surface(surface[missing], features, lookup)
        values[missing_rows[supported]] = recovered[supported].to(values.dtype)
        display_interpolated = int(supported.sum())
        if observer is not None:
            observer.recovered(missing_rows[supported], 1)
        remaining_rows = missing_rows[~supported]
        if len(remaining_rows):
            rows = _nearest_local(points[remaining_rows], lookup)
            retry = rows < 0
            if retry.any():
                rows[retry] = _nearest_local(surface[remaining_rows[retry]], lookup)
            far = rows < 0
            outside_radius = int(far.sum())
            if outside_radius:
                texels = remaining_rows[far]
                anchors = torch.stack((points[texels], surface[texels]), dim=1)
                donors, distances = _nearest_occupied(anchors.reshape(-1, 3), coords)
                distance, anchor = distances.reshape(-1, 2).min(dim=1)
                if not torch.isfinite(distance).all():
                    raise ValueError("Material bake: no finite distance to decoded material")
                anchor = torch.where(finite[texels], anchor, 1)
                donor = donors.reshape(-1, 2).gather(1, anchor[:, None]).flatten()
                rows[far] = donor
                # Retain enough provenance to inspect these specific extrapolations in a replay.
                examples = list(zip(texels[:8].tolist(), anchor[:8].tolist(),
                                    anchors[:8].tolist(), coords[donor[:8]].tolist(), distance[:8].tolist()))
                print(f"Material extrapolation: count={outside_radius} "
                      f"max_distance_voxels={float(distance.max()):.4f} "
                      f"(covered_row, anchor_0_projected_1_surface, anchors_xyz, donor_xyz, distance)={examples}",
                      flush=True)
            values[remaining_rows] = features[rows.long()].to(values.dtype)
            if observer is not None:
                observer.recovered(remaining_rows, 2, donors=rows, far=far)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite decoded material reached the bake; inspect texture decoder output")
    if observer is not None:
        observer.final(values)
        # Read-only counterfactual using the existing surface-retry interpolation.
        # Chunked to keep the extra temporary workspace small; never feeds the bake.
        for start in range(0, len(surface), 8192):
            direct, supported = _retry_surface(surface[start:start+8192], features, lookup)
            observer.direct(start, direct, supported)
            del direct, supported
    quantized_zero = (values < 1 / 255).all(dim=1)
    print(f"Material support: covered={len(values)} invalid_projection={int((~finite).sum())} "
          f"unsupported={misses} display_interpolated={display_interpolated} nearest_voxel={misses - display_interpolated} unresolved=0 "
          f"outside_radius={outside_radius} supported_zero_pbr={int((quantized_zero & ~missing).sum())}", flush=True)
    return values
