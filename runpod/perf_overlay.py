"""Validate the inherited runtime before layering the Python-only experiments."""
import hashlib
import os
from pathlib import Path

try:
    from .memory_only import patched_pipeline, patched_performance_pipeline, patched_performance_sampler
except ImportError:
    from memory_only import patched_pipeline, patched_performance_pipeline, patched_performance_sampler

BASE_REVISION = "29bfa62366d461f36f864f992f8b539567bd90a6"
STOCK_PIPELINE_SHA256 = "e2addfca672354284b23d1541a8f49228d5a727d49220fcb8512cca2cdd38ce9"
CUMESH_ANCHOR = "        for m, v in zip(meshes, tex_voxels):\n"
CUMESH_INSERT = """            if self.low_vram:
                # CuMesh allocates directly from CUDA when building mesh edges.
                torch.cuda.empty_cache()
"""

def expected_inherited_pipeline(stock):
    if hashlib.sha256(stock.encode("utf-8")).hexdigest() != STOCK_PIPELINE_SHA256:
        raise ValueError("Unexpected stock pipeline hash")
    if stock.count(CUMESH_ANCHOR) != 1:
        raise ValueError("Unexpected CuMesh anchor")
    return patched_pipeline(stock.replace(CUMESH_ANCHOR, CUMESH_ANCHOR + CUMESH_INSERT, 1))

def overlay_sources(stock, inherited, sampler, revision):
    if revision != BASE_REVISION:
        raise ValueError("Unexpected base worker revision")
    if inherited != expected_inherited_pipeline(stock):
        raise ValueError("Inherited pipeline differs from verified build #110 contract")
    return patched_performance_pipeline(inherited), patched_performance_sampler(sampler)

if __name__ == "__main__":
    import sys
    stock, pipeline, sampler = map(Path, sys.argv[1:4])
    new_pipeline, new_sampler = overlay_sources(stock.read_text(), pipeline.read_text(),
                                                sampler.read_text(), os.environ.get("SPATIALA_REVISION"))
    pipeline.write_text(new_pipeline)
    sampler.write_text(new_sampler)
    print("Verified base worker and applied Python-only performance overlay")
