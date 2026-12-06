"""Two-pass weighted quad assembly using the original global hash and split rule."""
import os
import logging
import torch

LOG = logging.getLogger(__name__)

def weighted_faces(coords, flags, weights, offsets, split1, split2, hashmap, lookup, grid, chunk=None):
    chunk = int(os.getenv("SPATIALA_GEOMETRY_CHUNK_ROWS", "131072")) if chunk is None else chunk
    if chunk < 1:
        raise ValueError("geometry chunk must be positive")
    verify = os.getenv("SPATIALA_GEOMETRY_PRESERVE") == "1"
    summary = {"active_voxels":len(coords),"predicted_intersections":0,"missing_corner_quads":0,
               "outside_grid_quads":0,"valid_quads":0,"lookup_mismatch":0}
    bounds = torch.tensor(grid,dtype=coords.dtype,device=coords.device)
    if verify:
        # Verify key identity for every active row, catching duplicate coords,
        # out-of-grid coords and native hash collision/overflow issues.
        for start in range(0,len(coords),chunk):
            block=coords[start:start+chunk]
            if not bool(((block>=0)&(block<bounds)).all().item()):
                raise ValueError("Dual-grid active coordinate outside declared grid")
            keys=torch.cat((torch.zeros_like(block[:,:1]),block),dim=1)
            got=lookup(*hashmap,keys,*grid).long()
            expected=torch.arange(start,start+len(block),device=coords.device)
            if not bool((got.reshape(-1)==expected).all().item()):
                raise ValueError("Dual-grid hash identity mismatch or duplicate active coordinates")
    def quads(start, count=False):
        end = min(start + chunk, len(coords))
        # Boolean indexing preserves stock voxel-major, axis-minor order.
        neighbors = (coords[start:end, None, None, :] + offsets)[flags[start:end]]
        if verify:
            inside=((neighbors>=0)&(neighbors<bounds)).all(dim=2).all(dim=1)
            if count:
                summary["predicted_intersections"]+=len(neighbors)
                summary["outside_grid_quads"]+=int((~inside).sum().item())
            neighbors=neighbors[inside]
        if not len(neighbors):
            return coords.new_empty((0, 4), dtype=torch.int32)
        keys = torch.cat((torch.zeros_like(neighbors.reshape(-1, 3)[:, :1]),
                          neighbors.reshape(-1, 3)), dim=1)
        indices = lookup(*hashmap, keys, *grid).reshape(-1, 4).int()
        valid=(indices != 0xffffffff).all(dim=1)
        if verify:
            found=indices[valid].long()
            if len(found) and (not bool(((found>=0)&(found<len(coords))).all().item())
                    or not bool((coords[found]==neighbors[valid]).all().item())):
                raise ValueError("Dual-grid lookup returned incorrect corner coordinates")
            if count:
                summary["missing_corner_quads"]+=int((~valid).sum().item())
                summary["valid_quads"]+=len(found)
        return indices[valid].int()
    counts = []
    for start in range(0, len(coords), chunk):
        counts.append(len(quads(start, count=True)))
    # Only the final face tensor is allocated at full size.
    faces = coords.new_empty((sum(counts) * 2, 3), dtype=torch.int32)
    cursor = 0
    for start, count in zip(range(0, len(coords), chunk), counts):
        if not count:
            continue
        indices = quads(start)
        if len(indices) != count:
            raise RuntimeError("Geometry hash lookup changed between passes")
        w = weights[indices]
        part = torch.where(w[:, 0] * w[:, 2] > w[:, 1] * w[:, 3],
                           indices[:, split1], indices[:, split2]).reshape(-1, 3)
        faces[cursor:cursor + count * 2].copy_(part)
        cursor += count * 2
        del indices, w, part
    if verify:
        LOG.info("Dual-grid validation: %s",summary)
        if __package__:
            from .geometry_audit import record
        else:
            from geometry_audit import record
        record("dual_grid",summary)
    return faces
