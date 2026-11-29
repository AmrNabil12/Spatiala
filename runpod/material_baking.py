"""Bake supported PBR samples without color/opacity threshold-based retouching."""
import numpy as np
import torch


@torch.inference_mode()
def bake_material_samples(
    attributes, coords, layout, *, grid_size, projected_positions,
    surface_positions, source_triangles, aabb_min, voxel_size, grid_sample,
    chunk_size=524288,
):
    """Use packed occupancy and premultiplied color in the existing GPU sampler.

    Return straight RGB for glTF, the sampled alpha/PBR channels, an explicit
    validity mask, and diagnostic counts. Recovery only touches unsupported
    queries, never samples selected by their brightness or opacity.
    """
    if chunk_size <= 0:
        raise ValueError("Material bake chunk_size must be positive.")
    if not len(attributes) or attributes.ndim != 2:
        raise ValueError("No decoded material voxels are available.")
    color, alpha = layout['base_color'], layout['alpha']
    source = attributes.float()
    device = source.device
    if source[:, color].shape[1] != 3 or source[:, alpha].shape[1] != 1:
        raise ValueError("Material layout must contain three RGB channels and one alpha channel.")
    finite = torch.isfinite(source).all(dim=1)
    if not finite.any().item():
        raise ValueError("No finite decoded material voxels are available.")
    clean = torch.where(finite[:, None], source, 0).clamp(0, 1)
    # Keep raw channels as well: fully transparent colors remain representable.
    packed = torch.cat((clean, clean[:, color] * clean[:, alpha], finite[:, None].float()), dim=1).contiguous()
    sample_coords = torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=1).contiguous()
    channels = source.shape[1]
    shape = torch.Size([1, channels + 4, *grid_size.tolist()])
    values = torch.zeros((len(projected_positions), channels), device=device, dtype=torch.float32)
    valid = torch.zeros(len(projected_positions), dtype=torch.bool, device=device)
    changed = torch.zeros_like(valid)
    report = dict(nonfinite_voxels=int((~finite).sum().item()),
                  clamped_voxels=int((finite & ((source < 0) | (source > 1)).any(dim=1)).sum().item()),
                  primary_missing=0, surface_recovered=0, normal_recovered=0)
    del clean, source
    epsilon = 1e-6

    def query(points):
        result = torch.zeros((len(points), channels), device=device, dtype=torch.float32)
        supported = torch.zeros(len(points), dtype=torch.bool, device=device)
        reweighted = torch.zeros_like(supported)
        rows = torch.isfinite(points).all(dim=1).nonzero().flatten()
        if not len(rows):
            return result, supported, reweighted
        samples = grid_sample(
            packed, sample_coords, shape=shape,
            grid=((points[rows] - aabb_min) / voxel_size).reshape(1, -1, 3).contiguous(),
            mode='trilinear',
        ).reshape(-1, channels + 4).float()
        support = samples[:, -1:]
        usable = (support[:, 0] > epsilon) & torch.isfinite(samples).all(dim=1)
        # FlexGEMM already normalizes occupied neighbors. A denominator below
        # one only needs correction when nonfinite source voxels were excluded.
        denominator = torch.where((support - 1).abs() <= epsilon, 1, support.clamp_min(epsilon))
        straight = samples[:, :channels] / denominator
        alpha_mass = samples[:, alpha]
        color_denominator = torch.where((alpha_mass - 1).abs() <= epsilon, 1, alpha_mass.clamp_min(epsilon))
        rgb = torch.where(alpha_mass > epsilon,
                          samples[:, channels:channels + 3] / color_denominator,
                          straight[:, color])
        reweighted[rows] = usable & ((rgb - straight[:, color]).abs().amax(dim=1) > 1 / 255)
        straight[:, color] = rgb
        result[rows] = torch.where(usable[:, None], straight.clamp(0, 1), 0)
        supported[rows] = usable
        return result, supported, reweighted

    for start in range(0, len(values), chunk_size):
        end = min(start + chunk_size, len(values))
        block, good, altered = query(projected_positions[start:end])
        missing = (~good).nonzero().flatten()
        report['primary_missing'] += len(missing)
        if len(missing):
            recovered, found, adjusted = query(surface_positions[start:end][missing])
            block[missing[found]] = recovered[found]
            altered[missing[found]] = adjusted[found]
            good[missing[found]] = True
            report['surface_recovered'] += int(found.sum().item())
        # Half a voxel covers quantization uncertainty around the original
        # surface. It cannot expand into an unbounded nearest-color search.
        for direction in (0.5, -0.5):
            missing = (~good).nonzero().flatten()
            if not len(missing):
                break
            triangles = source_triangles[start:end][missing]
            normals = torch.nn.functional.normalize(torch.linalg.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=1), dim=1)
            points = projected_positions[start:end][missing] + direction * voxel_size.min() * normals
            recovered, found, adjusted = query(points)
            block[missing[found]] = recovered[found]
            altered[missing[found]] = adjusted[found]
            good[missing[found]] = True
            report['normal_recovered'] += int(found.sum().item())
        values[start:end], valid[start:end], changed[start:end] = block, good, altered
    report['opacity_reweighted'] = int(changed.sum().item())
    report['zero_alpha_samples'] = int((valid & (values[:, alpha].flatten() <= epsilon)).sum().item())
    report['unresolved'] = int((~valid).sum().item())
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
