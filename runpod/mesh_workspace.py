"""Apply the inference-only mesh workspace lifetime change to a pinned runtime copy."""
import hashlib
from pathlib import Path


STOCK_SHA256 = "112bd474d580f279ac196129f7989df6fdafa7ed7e08c350f2b386553e73e17d"
RELATIVE_PATH = Path("o_voxel/convert/flexible_dual_grid.py")
ANCHOR = b"    # Construct triangles\n    if not train:\n"
RELEASE = b"        # Triangle construction uses quad_indices and no longer needs these neighbor coordinates.\n        del edge_neighbor_voxel, connected_voxel\n"


def patched_source(original):
    if hashlib.sha256(original).hexdigest() != STOCK_SHA256 or original.count(ANCHOR) != 1:
        raise ValueError("Unexpected o_voxel converter source. Check the pinned upstream revision.")
    return original.replace(ANCHOR, ANCHOR + RELEASE, 1)


if __name__ == "__main__":
    import sys

    path = Path(sys.argv[1])
    path.write_bytes(patched_source(path.read_bytes()))
