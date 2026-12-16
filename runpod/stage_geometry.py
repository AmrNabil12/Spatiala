"""Read-only stage geometry evidence on the normal generation path.

No resampling, decimation, CUDA rasterization, or repair. The complete mesh is
rasterized on CPU in face batches. For key stages, save exact triangles whose
projected bounding box intersects the fixed skull ROI, including original
vertex indices. Whole raw meshes can exceed the delivery limit.
"""
from contextlib import contextmanager, ExitStack
from functools import wraps
import json
import logging
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

if __package__:
    from .geometry_depth import CAMERA, STAGES, WIDTH, HEIGHT, FACE_BATCH, MAX_HOST_VERTEX_BYTES, DepthRaster, projection, host, save_depth
else:
    from geometry_depth import CAMERA, STAGES, WIDTH, HEIGHT, FACE_BATCH, MAX_HOST_VERTEX_BYTES, DepthRaster, projection, host, save_depth

LOG = logging.getLogger(__name__)
ROI_CAP = 1_000_000
ROI_STAGES = {"01_raw_dual_grid", "05_remesh", "08_final_glb"}

def roi_mask(triangles, matrix):
    xy = triangles @ matrix[:2, :3].T + matrix[:2, 3]
    lo, hi = xy.min(axis=1), xy.max(axis=1)
    cx, cy = CAMERA["roi_center"]
    rx, ry = CAMERA["roi_radii"]
    # Keep a context margin and include crossing triangles without clipping.
    return ((hi[:, 0] >= cx-rx-16) & (lo[:, 0] <= cx+rx+16)
            & (hi[:, 1] >= cy-ry-16) & (lo[:, 1] <= cy+ry+16))

class StageTrace:
    def __init__(self, directory, raster=None):
        self.directory = Path(directory) / "geometry-depth"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.raster = raster or DepthRaster()
        self.report = {"camera": CAMERA, "stages": {}, "expected": list(STAGES.values()),
                       "roi_face_cap": ROI_CAP, "roi_scope": "fixed historical skull camera; all intersecting projected bounding boxes with 16px margin, all depths",
                       "environment": {k: os.getenv(k) for k in (
                           "SPATIALA_REVISION", "SPATIALA_MEMORY_ONLY", "SPATIALA_FINAL_ONLY_SAMPLING",
                           "SPATIALA_PACKED_COORD_UNIQUE", "SPATIALA_1536_SPARSE_SDPA",
                           "SPATIALA_1536_LR_SDPA_MATH", "SPATIALA_1536_LR_SDPA_EFFICIENT_BF16",
                           "SPATIALA_1536_HR_SDPA_MATH", "SPATIALA_1536_HR_SDPA_HYBRID",
                           "SPATIALA_REUSE_COND_RESIDENCY", "SPATIALA_VANILLA_EXPORT")}}
        self.flush()

    def flush(self):
        self.report["complete"] = all(self.report["stages"].get(x, {}).get("status") == "captured"
                                      for x in self.report["expected"])
        (self.directory / "stage-report.json").write_text(json.dumps(self.report, indent=2))

    def skip(self, stage, reason):
        label = STAGES[stage]
        self.report["stages"][label] = {"status": "unavailable", "reason": reason}
        self.flush()

    def capture(self, stage, value):
        label = STAGES[stage]
        if label in self.report["stages"]:
            return
        try:
            started = time.monotonic()
            v, f = (value.vertices, value.faces) if hasattr(value, "vertices") else value[:2]
            if len(v.shape) != 2 or v.shape[1] != 3 or len(f.shape) != 2 or f.shape[1] != 3:
                raise ValueError("Expected Vx3 vertices and Fx3 faces")
            if len(v) * 12 > MAX_HOST_VERTEX_BYTES:
                raise ValueError("CPU vertex copy exceeds limit")
            # Reuse a single CPU vertex copy for depth and exact ROI geometry.
            verts = host(v, np.float32)
            space = "glb" if stage == "9.to_glb" else "upstream"
            matrix = projection(space)
            depth = np.full((HEIGHT, WIDTH), np.inf, np.float32)
            want_roi = label in ROI_STAGES
            triangles, indices, face_ids = [], [], []
            selected = 0
            for start in range(0, len(f), FACE_BATCH):
                face = host(f[start:start+FACE_BATCH], np.int64)
                status = self.raster.raster(verts, len(verts), face, len(face), matrix, depth, WIDTH, HEIGHT)
                if status:
                    raise ValueError("Rasterizer rejected mesh: " + str(status))
                if want_roi:
                    tri = verts[face]
                    mask = roi_mask(tri, matrix)
                    selected += int(mask.sum())
                    if selected <= ROI_CAP:
                        triangles.append(tri[mask])
                        indices.append(face[mask].astype(np.int32))
                        face_ids.append((start + np.flatnonzero(mask)).astype(np.int64))
                    else:
                        # Never publish a truncated mesh as complete evidence.
                        triangles.clear()
                        indices.clear()
                        face_ids.clear()
            meta = dict(stage=stage, space=space, vertices=len(v), faces=len(f), elapsed_s=time.monotonic()-started)
            summary = save_depth(self.directory, label, depth, meta)
            row = {"status": "captured", **meta, **summary}
            if want_roi:
                row["roi_triangles"] = selected
                row["roi_mesh_status"] = "cap_exceeded" if selected > ROI_CAP else "captured"
                if selected <= ROI_CAP:
                    np.savez_compressed(self.directory / (label + "-roi-mesh.npz"),
                        triangles=np.concatenate(triangles) if triangles else np.empty((0,3,3), np.float32),
                        original_vertex_indices=np.concatenate(indices) if indices else np.empty((0,3), np.int32),
                        original_face_indices=np.concatenate(face_ids) if face_ids else np.empty((0,), np.int64))
            self.report["stages"][label] = row
            self.flush()
            LOG.info("Geometry stage %s: %d vertices, %d faces", label, len(v), len(f))
        except Exception as exc:
            LOG.exception("Stage evidence unavailable: %s", label)
            self.skip(stage, type(exc).__name__ + ": " + str(exc)[:500])

@contextmanager
def instrument(trace, fdg, mesh_cls, cu_cls, remeshing, exporters, cuda):
    """Wrap exact call boundaries; return original objects and restore on exit."""
    exporting = False
    with ExitStack() as stack:
        def wrap(obj, name, fn):
            original = getattr(obj, name)
            @wraps(original)
            def observed(*args, **kwargs):
                return fn(original, *args, **kwargs)
            stack.enter_context(patch.object(obj, name, observed))

        def raw(fn, *args, **kw):
            out = fn(*args, **kw)
            trace.capture("trellis2.models.sc_vaes.fdg_vae.flexible_dual_grid_to_mesh", out)
            return out
        def fill(fn, mesh, *args, **kw):
            out = fn(mesh, *args, **kw)
            trace.capture("after_decoder_fill_holes", mesh)
            return out
        def initial(fn, mesh, *args, **kw):
            out = fn(mesh, *args, **kw)
            trace.capture("after_initial_simplify", mesh)
            return out
        def remesh(fn, *args, **kw):
            trace.capture("before_native_remesh", args[:2])
            out = fn(*args, **kw)
            trace.capture("cumesh.remeshing.remesh_narrow_band_dc", out)
            return out
        def uv(fn, mesh, *args, **kw):
            if exporting:
                stage = "after_final_simplify"
                try:
                    # CuMesh.read creates GPU tensors. Only perform this extra read
                    # if the same conservative guard used in memory_probe permits.
                    size = 24 * (mesh.num_vertices + mesh.num_faces)
                    free, _ = cuda.mem_get_info()
                    reserved = cuda.memory_reserved()
                    budget = 48_000_000_000 if os.getenv("SPATIALA_GPU_TIER") == "48" else 23_000_000_000
                    if size > 96*1024**2 or min(free, budget-reserved) < 1024**3 + size:
                        trace.skip(stage, "CuMesh.read headroom guard")
                    else:
                        trace.capture(stage, mesh.read())
                except Exception as exc:
                    trace.skip(stage, type(exc).__name__)
            out = fn(mesh, *args, **kw)
            if exporting:
                trace.capture("after_uv_unwrap", out[:2])
            return out
        def export(fn, *args, **kw):
            nonlocal exporting
            exporting = True
            try:
                out = fn(*args, **kw)
                trace.capture("9.to_glb", out)
                return out
            finally:
                exporting = False

        wrap(fdg, "flexible_dual_grid_to_mesh", raw)
        wrap(mesh_cls, "fill_holes", fill)
        wrap(mesh_cls, "simplify", initial)
        wrap(remeshing, "remesh_narrow_band_dc", remesh)
        wrap(cu_cls, "uv_unwrap", uv)
        for exporter in exporters:
            wrap(exporter, "to_glb", export)
        yield

@contextmanager
def stage_geometry(directory, params):
    if os.getenv("SPATIALA_STAGE_GEOMETRY", "0") != "1":
        yield
        return
    if params.pipeline_type != "1536_cascade" or not params.remesh:
        raise ValueError("Stage geometry diagnostics require 1536_cascade with remesh")
    if os.getenv("SPATIALA_MEM_PROFILE", "0") == "1":
        raise ValueError("Disable full memory profiling for stage geometry diagnostics")
    import torch
    import cumesh
    import o_voxel.postprocess as postprocess
    import o_voxel.postprocess_upstream as upstream
    from trellis2.models.sc_vaes import fdg_vae
    from trellis2.representations.mesh.base import Mesh
    trace = StageTrace(directory)
    trace.report["gpu"] = torch.cuda.get_device_name()
    trace.report["params"] = params.model_dump()
    try:
        with instrument(trace, fdg_vae, Mesh, cumesh.CuMesh, cumesh.remeshing,
                        [postprocess, upstream], torch.cuda):
            yield
    finally:
        trace.flush()
