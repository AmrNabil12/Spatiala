"""Retain the decoded geometry/voxel correspondence before geometry processing."""
import logging
import time

import torch


log = logging.getLogger("trellis2.material_source")


def closest_barycentrics(points, triangles):
    """Closest point on each chosen face, without float32 Gram cancellation.

    The BVH chooses the face. Double precision cross products give its plane
    projection; exterior projections use the closest of its three segments.
    """
    work, points = triangles.double(), points.double()
    a, b, c = work.unbind(1)
    normal = torch.linalg.cross(b - a, c - a)
    area_squared = normal.square().sum(1)
    if not ((area_squared > 0) & torch.isfinite(area_squared)).all().item():
        raise RuntimeError("Material reference contains a degenerate source face.")
    plane = points - (((points - a) * normal).sum(1) / area_squared)[:, None] * normal
    weights = torch.stack([
        (torch.linalg.cross(b - plane, c - plane) * normal).sum(1),
        (torch.linalg.cross(c - plane, a - plane) * normal).sum(1),
        (torch.linalg.cross(a - plane, b - plane) * normal).sum(1),
    ], dim=1) / area_squared[:, None]
    outside = (weights < 0).any(1)
    if outside.any().item():
        vertices, query = work[outside], points[outside, None]
        edge_start = vertices
        edges = vertices.roll(-1, dims=1) - edge_start
        t = (((query - edge_start) * edges).sum(2) / edges.square().sum(2)).clamp(0, 1)
        edge_points = edge_start + t[..., None] * edges
        nearest = (query - edge_points).square().sum(2).argmin(1)
        t = t.gather(1, nearest[:, None])[:, 0]
        boundary_weights = torch.zeros_like(vertices[:, :, 0])
        boundary_weights.scatter_(1, nearest[:, None], (1 - t)[:, None])
        boundary_weights.scatter_(1, ((nearest + 1) % 3)[:, None], t[:, None])
        weights[outside] = boundary_weights
    weights = weights.clamp(0, 1)
    weights /= weights.sum(1, keepdim=True)
    if not torch.isfinite(weights).all().item():
        raise RuntimeError("Material projection produced nonfinite barycentric coordinates.")
    return weights.float()


class DecodedMaterialSource:
    """A read-only material reference, independent of CuMesh's working mesh."""

    @torch.inference_mode()
    def __init__(self, vertices, faces, vertex_voxel_coords, bvh_factory, chunk_size=1048576):
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertex_voxel_coords.shape != vertices.shape:
            raise ValueError("Decoded vertices must retain one Nx3 voxel identity per vertex.")
        if vertex_voxel_coords.dtype not in (torch.int32, torch.int64):
            raise ValueError("Decoded vertex voxel identities must be integers.")
        if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
            raise ValueError("Decoded material source must contain triangle faces.")
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("Decoded material source contains invalid vertex indices.")
        if not torch.isfinite(vertices).all().item():
            raise RuntimeError("Geometry decoder produced nonfinite vertices.")
        # Zero-area primitives have no surface and make native BVH projection
        # undefined. Exclude them from this read-only reference, not the output mesh.
        masks = []
        for block in faces.split(chunk_size):
            triangles = vertices[block.long()]
            cross = torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            masks.append(cross.square().sum(1) > 0)
        keep = torch.cat(masks)
        excluded = int((~keep).sum().item())
        self.faces = faces[keep] if excluded else faces
        self.vertices, self.vertex_voxel_coords = vertices, vertex_voxel_coords
        if not len(self.faces):
            raise RuntimeError("Geometry decoder produced no nondegenerate material surface.")
        log.info("Material reference: decoded_vertices=%d decoded_faces=%d zero_area_faces=%d reference_faces=%d",
                 len(vertices), len(faces), excluded, len(self.faces))
        del masks, keep, triangles, cross
        if vertices.is_cuda:
            # CuBVH allocates outside PyTorch's allocator. Release only unused
            # cached blocks; every live decoded tensor remains unchanged.
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(vertices.device)
            log.info("Before material BVH: free_vram_gib=%.2f total_vram_gib=%.2f", free / 2**30, total / 2**30)
        started = time.perf_counter()
        self.bvh = bvh_factory(vertices, self.faces)
        log.info("Decoded material BVH ready in %.2fs", time.perf_counter() - started)

    @torch.inference_mode()
    def project(self, points, chunk_size=524288):
        if not torch.isfinite(points).all().item():
            raise RuntimeError("UV rasterization produced nonfinite surface positions.")
        projected = torch.empty_like(points)
        barycentric = torch.empty_like(points)
        source_coords = self.vertex_voxel_coords.new_empty((len(points), 3, 3))
        maximum_distance = 0.
        for start in range(0, len(points), chunk_size):
            block = points[start:start + chunk_size]
            distances, face_ids, _ = self.bvh.unsigned_distance(block, return_uvw=False)
            if not torch.isfinite(distances).all().item() or (face_ids < 0).any() or (face_ids >= len(self.faces)).any():
                raise RuntimeError("Material BVH returned an invalid distance or source face ID.")
            vertex_ids = self.faces[face_ids.long()].long()
            triangles = self.vertices[vertex_ids]
            weights = closest_barycentrics(block, triangles)
            end = start + len(block)
            projected[start:end] = (triangles * weights[..., None]).sum(1)
            barycentric[start:end] = weights
            source_coords[start:end] = self.vertex_voxel_coords[vertex_ids]
            maximum_distance = max(maximum_distance, float(distances.max()))
        log.info("Material projection: texels=%d nonfinite=0 maximum_distance=%.8g", len(points), maximum_distance)
        return projected, source_coords, barycentric
