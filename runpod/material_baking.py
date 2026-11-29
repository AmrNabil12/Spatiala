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

    def sample(self, points, chunk_size):
        result = self.features.new_empty((len(points), self.features.shape[1]))
        for start in range(0, len(points), chunk_size):
            query = points[start:start + chunk_size]
            base = torch.floor(query - .5).long()
            neighbors = base[:, None, :] + self.offsets
            inside = ((neighbors >= 0) & (neighbors < self.dimensions)).all(dim=2)
            keys = (neighbors[..., 0] * self.dimensions[1] + neighbors[..., 1]) * self.dimensions[2] + neighbors[..., 2]
            slots = torch.searchsorted(self.keys, keys.contiguous())
            candidate = slots.clamp_max(len(self.keys) - 1)
            present = inside & (slots < len(self.keys)) & (self.keys[candidate] == keys)
            fraction = query - (base.float() + .5)
            weights = torch.where(self.offsets.bool()[None], fraction[:, None], 1 - fraction[:, None]).prod(dim=2)
            weights = torch.where(present, weights, 0)
            weights /= weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
            values = self.features[self.rows[candidate]]
            result[start:start + len(query)] = (values * weights[..., None]).sum(dim=1)
        return result


# Supported subtriangles cover a hole using only points on its source face.
_ANCHORS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1],
                     [.5, .5, 0], [0, .5, .5], [.5, 0, .5], [1/3, 1/3, 1/3]])
_SUBTRIANGLES = []
for _a in range(7):
    for _b in range(_a + 1, 7):
        for _c in range(_b + 1, 7):
            _matrix = _ANCHORS[[_a, _b, _c]].T
            _area = abs(np.linalg.det(_matrix))
            if _area > 1e-12:
                _SUBTRIANGLES.append((round(_area, 12), (_a, _b, _c), np.linalg.inv(_matrix)))
_SUBTRIANGLES.sort(key=lambda item: (item[0], item[1]))


def _interpolate_material(samples, weights, layout):
    """Positive interpolation of PBR channels with opacity-weighted color."""
    values = (samples * weights[..., None]).sum(1)
    straight = values[:, layout['base_color']].clone()
    mass = weights[..., None] * samples[:, :, layout['alpha']]
    color = (samples[:, :, layout['base_color']] * mass).sum(1) / mass.sum(1).clamp_min(1e-6)
    values[:, layout['base_color']] = torch.where(mass.sum(1) > 1e-6, color, straight)
    adjusted = (values[:, layout['base_color']] - straight).abs().amax(1) > 1 / 255
    return values.clamp(0, 1), adjusted


def _seed_surface_vertices(values, supported, observations, vertex_ids, weights, layout):
    """Use existing visible texels as evidence when a vertex has no voxel data."""
    mass = values.new_zeros(len(values))
    sums = values.new_zeros((len(values), values.shape[1] + 3))
    packed = torch.cat((observations,
                        observations[:, layout['base_color']] * observations[:, layout['alpha']]), 1)
    for corner in range(3):
        ids, weight = vertex_ids[:, corner], weights[:, corner].clamp(0, 1)
        use = (~supported[ids]) & torch.isfinite(weight) & (weight > 0)
        mass.index_add_(0, ids[use], weight[use])
        sums.index_add_(0, ids[use], packed[use] * weight[use, None])
    seeded = (~supported) & (mass > 0)
    straight = sums[seeded, :values.shape[1]] / mass[seeded, None]
    alpha = straight[:, layout['alpha']]
    premultiplied = sums[seeded, values.shape[1]:] / mass[seeded, None]
    straight[:, layout['base_color']] = torch.where(
        alpha > 1e-6, premultiplied / alpha.clamp_min(1e-6), straight[:, layout['base_color']])
    values[seeded], supported[seeded] = straight.clamp(0, 1), True
    return int(seeded.sum().item())


def complete_material_on_mesh(vertices, faces, values, supported, target_vertices, target_weights, layout):
    """Extend a partial material field along mesh edges with fixed boundaries.

    Solve a positive, inverse-edge-length graph Laplacian only for unsupported
    vertices. Components without any supported boundary remain unsupported.
    Vertex IDs refer to the mesh before UV splitting, so UV islands cannot
    borrow from unrelated islands but a geometric UV seam stays connected.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve

    result, valid = values.clone(), supported.clone()
    missing = (~valid).nonzero().flatten()
    initial_missing = len(missing)
    if initial_missing:
        positions = vertices.detach().cpu().double().numpy()
        # Only faces incident to an unknown vertex contribute to this system.
        incident = faces[(~valid[faces.long()]).any(1)].detach().cpu().long().numpy()
        edges = np.concatenate((incident[:, [0, 1]], incident[:, [1, 2]], incident[:, [2, 0]]))
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        lengths = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
        keep = np.isfinite(lengths) & (lengths > 0)
        edges, lengths = edges[keep], lengths[keep]
        boundary = valid.cpu().numpy()
        unknown = missing.cpu().numpy()
        index = np.full(len(values), -1, dtype=np.int64)
        index[unknown] = np.arange(len(unknown))
        # Directed rows always start at an unknown; their other endpoint can
        # be either an unknown or an immutable Dirichlet boundary vertex.
        rows = np.concatenate((edges[:, 0], edges[:, 1]))
        cols = np.concatenate((edges[:, 1], edges[:, 0]))
        weights = np.concatenate((1 / lengths, 1 / lengths))
        keep = ~boundary[rows]
        rows, cols, weights = index[rows[keep]], cols[keep], weights[keep]
        internal = ~boundary[cols]
        adjacency = coo_matrix((weights[internal], (rows[internal], index[cols[internal]])),
                               shape=(len(unknown), len(unknown))).tocsr()
        degree = np.bincount(rows, weights=weights, minlength=len(unknown))
        boundary_mass = np.bincount(rows[~internal], weights=weights[~internal], minlength=len(unknown))
        count, components = connected_components(adjacency, directed=False)
        anchored = np.bincount(components, weights=boundary_mass, minlength=count) > 0
        solve = anchored[components]
        if solve.any():
            # Solve straight channels and premultiplied RGB together. Dividing
            # by solved alpha afterwards avoids dark transparent boundaries.
            packed = torch.cat((values, values[:, layout['base_color']] * values[:, layout['alpha']]), 1)
            source = packed.detach().cpu().double().numpy()
            rhs = np.zeros((len(unknown), source.shape[1]), dtype=np.float64)
            np.add.at(rhs, rows[~internal], weights[~internal, None] * source[cols[~internal]])
            laplacian = diags(degree) - adjacency
            system = laplacian[solve][:, solve].tocsc()
            solved = spsolve(system, rhs[solve])
            residual = system @ solved - rhs[solve]
            accurate = np.isfinite(solved).all() and np.all(
                np.abs(residual) <= 1e-8 * np.maximum(1, np.abs(rhs[solve])))
            if not accurate:
                raise RuntimeError('Surface material reconstruction did not converge to a finite solution.')
            solved = torch.as_tensor(solved, device=values.device, dtype=values.dtype)
            channels = values.shape[1]
            straight = solved[:, :channels].clone()
            alpha = straight[:, layout['alpha']]
            straight[:, layout['base_color']] = torch.where(
                alpha > 1e-6, solved[:, channels:channels + 3] / alpha.clamp_min(1e-6),
                straight[:, layout['base_color']])
            recovered = missing[torch.as_tensor(solve, device=missing.device)]
            result[recovered], valid[recovered] = straight.clamp(0, 1), True
    weights = target_weights.clamp(0, 1)
    well_formed = torch.isfinite(target_weights).all(1)
    well_formed &= (target_weights >= -1e-4).all(1) & (target_weights <= 1 + 1e-4).all(1)
    well_formed &= (target_weights.sum(1) - 1).abs() <= 1e-4
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
    good = well_formed & (valid[target_vertices] | (weights == 0)).all(1)
    samples, adjusted = _interpolate_material(result[target_vertices], weights, layout)
    report = dict(surface_vertex_missing=initial_missing,
                  surface_vertex_unanchored=int((~valid).sum().item()))
    return samples, good, adjusted, report


def _recover_source_triangles(points, triangles, barycentric, voxel_size, layout, query):
    """Interpolate supported face landmarks; never extrapolate past that face."""
    work, positions = triangles.double(), points.double()
    edge1, edge2 = work[:, 1] - work[:, 0], work[:, 2] - work[:, 0]
    # Reuse BVH barycentrics. Re-solving them from rounded 3D positions is
    # ill-conditioned on the very thin triangles common around fine edges.
    barycentric = barycentric.double()
    cross = torch.linalg.cross(edge1, edge2, dim=1)
    area_squared = cross.square().sum(1)
    stable = torch.isfinite(work).all(dim=(1, 2)) & torch.isfinite(positions).all(dim=1)
    stable &= (area_squared > 0) & torch.isfinite(barycentric).all(1)
    stable &= (barycentric.sum(1) - 1).abs() <= 1e-4
    stable &= (barycentric >= -1e-4).all(1) & (barycentric <= 1 + 1e-4).all(1)
    projected = (work * barycentric[..., None]).sum(1)
    stable &= (projected - positions).norm(dim=1) <= voxel_size.min() * .01
    barycentric = barycentric.clamp(0, 1)
    barycentric /= barycentric.sum(1, keepdim=True).clamp_min(1e-12)
    anchors = torch.tensor(_ANCHORS, device=points.device, dtype=points.dtype)
    locations = torch.einsum('kv,nvd->nkd', anchors, triangles)
    samples, supported, adjusted = query(locations.flatten(0, 1))
    samples = samples.reshape(len(points), 7, -1)
    supported, adjusted = supported.reshape(-1, 7), adjusted.reshape(-1, 7)
    result = samples.new_zeros((len(points), samples.shape[2]))
    good, altered = stable & False, stable & False
    normal = (cross / area_squared.sqrt().clamp_min(torch.finfo(torch.float64).tiny)[:, None]).float()
    for recovery_pass in range(2):
        if recovery_pass:
            # Exact on-face anchors take priority. Offset only the unresolved
            # faces, to account for source-voxel quantization at their boundary.
            for sign in (.5, -.5):
                face, landmark = ((~supported) & stable[:, None] & ~good[:, None]).nonzero(as_tuple=True)
                if not len(face):
                    break
                recovered, found, reweighted = query(locations[face, landmark] + sign * voxel_size.min() * normal[face])
                samples[face[found], landmark[found]] = recovered[found]
                adjusted[face[found], landmark[found]] = reweighted[found]
                supported[face[found], landmark[found]] = True
        for _, indices, inverse in _SUBTRIANGLES:
            rows = (stable & ~good & supported[:, indices].all(1)).nonzero().flatten()
            if not len(rows):
                continue
            transform = torch.tensor(inverse, device=points.device, dtype=torch.float64)
            weights = barycentric[rows] @ transform.T
            enclosed = (weights >= -1e-4).all(1) & (weights <= 1 + 1e-4).all(1)
            rows, weights = rows[enclosed], weights[enclosed].clamp(0, 1)
            if not len(rows):
                continue
            weights = (weights / weights.sum(1, keepdim=True)).float()
            values = samples[rows][:, indices]
            interpolated, reweighted = _interpolate_material(values, weights, layout)
            result[rows], good[rows] = interpolated, True
            altered[rows] = adjusted[rows][:, indices].any(1) | reweighted
    return result, good, altered


@torch.inference_mode()
def bake_material_samples(
    attributes, coords, layout, *, grid_size, projected_positions,
    surface_positions, source_triangles, source_barycentrics, aabb_min, voxel_size,
    chunk_size=524288, surface_context=None,
):
    """Use packed occupancy and premultiplied color with a reusable sparse grid.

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
    channels = source.shape[1]
    sampler = SparseMaterialGrid(packed, coords, grid_size)
    values = torch.zeros((len(projected_positions), channels), device=device, dtype=torch.float32)
    valid = torch.zeros(len(projected_positions), dtype=torch.bool, device=device)
    changed = torch.zeros_like(valid)
    bounds = source if finite.all().item() else source[finite]
    report = dict(total_voxels=len(source), nonfinite_voxels=int((~finite).sum().item()),
                  clamped_voxels=int((finite & ((source < 0) | (source > 1)).any(dim=1)).sum().item()),
                  source_channel_min=bounds.amin(dim=0).tolist(), source_channel_max=bounds.amax(dim=0).tolist(),
                  out_of_bounds_voxels=sampler.out_of_bounds,
                  covered_texels=len(values), primary_missing=0, surface_recovered=0,
                  normal_recovered=0, triangle_recovered=0, surface_graph_recovered=0)
    del clean, source, bounds
    epsilon = 1e-6

    def query(points):
        result = torch.zeros((len(points), channels), device=device, dtype=torch.float32)
        supported = torch.zeros(len(points), dtype=torch.bool, device=device)
        reweighted = torch.zeros_like(supported)
        rows = torch.isfinite(points).all(dim=1).nonzero().flatten()
        if not len(rows):
            return result, supported, reweighted
        samples = sampler.sample(((points[rows] - aabb_min) / voxel_size).contiguous(), chunk_size)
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
        missing = (~good).nonzero().flatten()
        if len(missing):
            recovered, found, adjusted = _recover_source_triangles(
                projected_positions[start:end][missing], source_triangles[start:end][missing],
                source_barycentrics[start:end][missing], voxel_size, layout, query)
            block[missing[found]] = recovered[found]
            altered[missing[found]] = adjusted[found]
            good[missing[found]] = True
            report['triangle_recovered'] += int(found.sum().item())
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
    missing = (~valid).nonzero().flatten()
    if len(missing) and surface_context is not None:
        # The exporter provides topology lazily, only when local probes and
        # source-face interpolation could not cover every visible texel.
        vertices, projected, faces, target_vertices, target_weights, observations = surface_context(missing)
        vertex_values, vertex_valid, _ = query(projected)
        absent = (~vertex_valid).nonzero().flatten()
        if len(absent):
            recovered, found, _ = query(vertices[absent])
            vertex_values[absent[found]], vertex_valid[absent[found]] = recovered[found], True
        vertex_missing = int((~vertex_valid).sum().item())
        seeded = 0
        if vertex_missing:
            rows, ids, weights = observations(vertex_valid, valid)
            seeded = _seed_surface_vertices(vertex_values, vertex_valid, values[rows], ids, weights, layout)
        recovered, found, adjusted, details = complete_material_on_mesh(
            vertices, faces, vertex_values, vertex_valid, target_vertices, target_weights, layout)
        values[missing[found]], valid[missing[found]] = recovered[found], True
        changed[missing[found]] = adjusted[found]
        report.update(details)
        report['surface_vertex_missing'] = vertex_missing
        report['surface_vertex_seeded'] = seeded
        report['surface_graph_recovered'] = int(found.sum().item())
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
