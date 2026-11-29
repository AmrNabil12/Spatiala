"""Bake supported PBR samples without color/opacity threshold-based retouching."""
import numpy as np
import torch


class SparseMaterialGrid:
    """Reuse a 64-bit sparse index for every eight-corner interpolation batch."""

    def __init__(self, features, coords, dimensions):
        self.features = features
        self.dimensions = dimensions.to(device=coords.device, dtype=torch.int64)
        if len(coords) != len(features) or coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("Material voxel coordinates must be Nx3 and match the attributes.")
        in_bounds = ((coords >= 0) & (coords < self.dimensions)).all(dim=1)
        self.out_of_bounds = int((~in_bounds).sum().item())
        rows = in_bounds.nonzero().flatten() if self.out_of_bounds else None
        source = coords if rows is None else coords[rows]
        if not len(source):
            raise ValueError("No material voxel coordinates lie inside the decoded grid.")
        keys = (source[:, 0].long() * self.dimensions[1] + source[:, 1]) * self.dimensions[2] + source[:, 2]
        self.keys, order = torch.sort(keys)
        self.rows = order if rows is None else rows[order]
        if (self.keys[1:] == self.keys[:-1]).any().item():
            raise ValueError("Decoded material voxel coordinates must be unique.")
        self.offsets = torch.tensor([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)],
                                    device=coords.device)

    def lookup(self, coords):
        """Gather exact voxel identities, including reordered decoder rows."""
        inside = ((coords >= 0) & (coords < self.dimensions)).all(dim=-1)
        keys = (coords[..., 0].long() * self.dimensions[1] + coords[..., 1]) * self.dimensions[2] + coords[..., 2]
        slots = torch.searchsorted(self.keys, keys.contiguous())
        candidate = slots.clamp_max(len(self.keys) - 1)
        present = inside & (slots < len(self.keys)) & (self.keys[candidate] == keys)
        values = self.features[self.rows[candidate]]
        return torch.where(present[..., None], values, 0), present

    def sample(self, points, chunk_size):
        result = self.features.new_empty((len(points), self.features.shape[1]))
        for start in range(0, len(points), chunk_size):
            query = points[start:start + chunk_size]
            base = torch.floor(query - .5).long()
            neighbors = base[:, None, :] + self.offsets
            values, present = self.lookup(neighbors)
            fraction = query - (base.float() + .5)
            weights = torch.where(self.offsets.bool()[None], fraction[:, None], 1 - fraction[:, None]).prod(dim=2)
            weights = torch.where(present, weights, 0)
            weights /= weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
            result[start:start + len(query)] = (values * weights[..., None]).sum(dim=1)
        return result


@torch.inference_mode()
def bake_material_samples(
    attributes, coords, layout, *, grid_size, projected_positions,
    source_voxel_coords, source_barycentrics, aabb_min, voxel_size,
    chunk_size=524288,
):
    """Use packed occupancy and premultiplied color with a reusable sparse grid.

    Return straight RGB for glTF, the sampled alpha/PBR channels, an explicit
    validity mask, and diagnostic counts. Original decoded face/voxel identities
    provide material where a deformed surface has no regular-grid support.
    """
    if chunk_size <= 0:
        raise ValueError("Material bake chunk_size must be positive.")
    if not len(attributes) or attributes.ndim != 2:
        raise ValueError("No decoded material voxels are available.")
    if source_voxel_coords.shape != (len(projected_positions), 3, 3) or source_barycentrics.shape != (len(projected_positions), 3):
        raise ValueError("Every projected texel requires three source voxel identities and barycentric weights.")
    color, alpha = layout['base_color'], layout['alpha']
    source = attributes.float()
    device = source.device
    if source[:, color].shape[1] != 3 or source[:, alpha].shape[1] != 1:
        raise ValueError("Material layout must contain three RGB channels and one alpha channel.")
    finite = torch.isfinite(source).all(dim=1)
    if not finite.all().item():
        raise RuntimeError(f"Material decoder produced {int((~finite).sum())} nonfinite voxels.")
    clean = source.clamp(0, 1)
    # Keep raw channels as well: fully transparent colors remain representable.
    packed = torch.cat((clean, clean[:, color] * clean[:, alpha], finite[:, None].float()), dim=1).contiguous()
    channels = source.shape[1]
    sampler = SparseMaterialGrid(packed, coords, grid_size)
    if sampler.out_of_bounds:
        raise RuntimeError(f"Material decoder produced {sampler.out_of_bounds} out-of-bounds voxels.")
    values = torch.zeros((len(projected_positions), channels), device=device, dtype=torch.float32)
    valid = torch.zeros(len(projected_positions), dtype=torch.bool, device=device)
    changed = torch.zeros_like(valid)
    report = dict(total_voxels=len(source), nonfinite_voxels=int((~finite).sum().item()),
                  clamped_voxels=int((finite & ((source < 0) | (source > 1)).any(dim=1)).sum().item()),
                  source_channel_min=source.amin(dim=0).tolist(), source_channel_max=source.amax(dim=0).tolist(),
                  out_of_bounds_voxels=sampler.out_of_bounds,
                  covered_texels=len(values),
                  primary_missing=0, source_face_samples=0)
    del clean, source
    epsilon = 1e-6

    def unpack(samples):
        support = samples[:, -1:]
        usable = (support[:, 0] > epsilon) & torch.isfinite(samples).all(dim=1)
        # Occupied neighbors are normalized. Account for tiny kernel weights
        # at its boundary where the sampler's denominator clamp is active.
        denominator = torch.where((support - 1).abs() <= epsilon, 1, support.clamp_min(epsilon))
        straight = samples[:, :channels] / denominator
        alpha_mass = samples[:, alpha]
        color_denominator = torch.where((alpha_mass - 1).abs() <= epsilon, 1, alpha_mass.clamp_min(epsilon))
        rgb = torch.where(alpha_mass > epsilon,
                          samples[:, channels:channels + 3] / color_denominator,
                          straight[:, color])
        reweighted = usable & ((rgb - straight[:, color]).abs().amax(dim=1) > 1 / 255)
        straight[:, color] = rgb
        result = torch.where(usable[:, None], straight.clamp(0, 1), 0)
        return result, usable, reweighted

    def query(points):
        samples = sampler.sample(((points - aabb_min) / voxel_size).contiguous(), chunk_size)
        return unpack(samples)

    if not torch.isfinite(projected_positions).all().item():
        raise RuntimeError("Material projection produced nonfinite positions.")
    for start in range(0, len(values), chunk_size):
        end = min(start + chunk_size, len(values))
        block, good, altered = query(projected_positions[start:end])
        missing = (~good).nonzero().flatten()
        report['primary_missing'] += len(missing)
        if len(missing):
            # FDG mesh vertices retain their original decoded voxel identity.
            # Evaluate that triangle's material, even when its deformed world
            # position lies outside all eight regular-grid kernel supports.
            weights = source_barycentrics[start:end][missing]
            vertex_coords = source_voxel_coords[start:end][missing]
            samples, present = sampler.lookup(vertex_coords)
            usable = present.all(1) & torch.isfinite(weights).all(1)
            usable &= (weights >= 0).all(1) & (weights.sum(1) - 1).abs().le(1e-5)
            recovered, found, adjusted = unpack((samples * weights[..., None]).sum(1))
            found &= usable
            block[missing[found]] = recovered[found]
            altered[missing[found]] = adjusted[found]
            good[missing[found]] = True
            report['source_face_samples'] += int(found.sum().item())
        values[start:end], valid[start:end], changed[start:end] = block, good, altered
    report['opacity_reweighted'] = int(changed.sum().item())
    report['zero_alpha_samples'] = int((valid & (values[:, alpha].flatten() <= epsilon)).sum().item())
    report['unresolved'] = int((~valid).sum().item())
    if report['unresolved']:
        # Keep concrete geometric evidence in the log if a future failure has
        # a different cause. This does not change any material or validity.
        examples = (~valid).nonzero().flatten()[:4]
        report['unsupported_examples'] = dict(
            projected_grid=((projected_positions[examples] - aabb_min) / voxel_size).tolist(),
            source_voxel_coords=source_voxel_coords[examples].tolist(),
            barycentric=source_barycentrics[examples].tolist())
    return values, valid, report


def pad_material_edges(channels, covered):
    """Extend complete PBR samples into UV margins; preserve covered texels."""
    import cv2

    if not covered.any() or covered.all():
        return
    distance, labels = cv2.distanceTransformWithLabels(
        (~covered).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    gutter = (~covered) & (distance <= 4)
    source = np.empty(int(labels.max()) + 1, dtype=np.int32)
    source[labels[covered]] = np.flatnonzero(covered)
    y, x = np.unravel_index(source[labels[gutter]], covered.shape)
    for channel in channels:
        channel[gutter] = channel[y, x]
