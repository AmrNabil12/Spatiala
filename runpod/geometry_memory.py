"""Two-pass weighted quad assembly using the original global hash and split rule."""
import os
import torch

def weighted_faces(coords, flags, weights, offsets, split1, split2, hashmap, lookup, grid, chunk=None):
    chunk = int(os.getenv("SPATIALA_GEOMETRY_CHUNK_ROWS", "131072")) if chunk is None else chunk
    if chunk < 1:
        raise ValueError("geometry chunk must be positive")
    def quads(start):
        end = min(start + chunk, len(coords))
        # Boolean indexing preserves stock voxel-major, axis-minor order.
        neighbors = (coords[start:end, None, None, :] + offsets)[flags[start:end]]
        if not len(neighbors):
            return coords.new_empty((0, 4), dtype=torch.int32)
        keys = torch.cat((torch.zeros_like(neighbors.reshape(-1, 3)[:, :1]),
                          neighbors.reshape(-1, 3)), dim=1)
        indices = lookup(*hashmap, keys, *grid).reshape(-1, 4).int()
        return indices[(indices != 0xffffffff).all(dim=1)].int()
    counts = []
    for start in range(0, len(coords), chunk):
        counts.append(len(quads(start)))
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
    return faces
