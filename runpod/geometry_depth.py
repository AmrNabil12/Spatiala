"""Read-only, bounded CPU depth evidence for the confirmed skull gap.

Fixed GLB-space orthographic camera from the local defective GLB inspection.
Upstream geometry uses (x,y,z); exporter maps it to (x,z,-y).
Only existing mesh tensors are copied, one stage at a time; no CUDA rasterizer,
mesh reconstruction, sampling of triangles, or modification of model tensors.
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw

CAMERA = dict(position=[2., 3., 1.], focal=[0., .27, 0.],
              up=[0., 1., 0.], parallel_scale=.36, full_size=2160,
              crop=[450, 1060, 1050, 1740], roi_center=[252, 301],
              roi_radii=[40, 55])
WIDTH, HEIGHT = 600, 680
FACE_BATCH = 262144
# Deliberate diagnostic limits; skipped stages are reported, never a quality gate.
MAX_HOST_VERTEX_BYTES = 2 * 1024**3
STAGES = {
    "trellis2.models.sc_vaes.fdg_vae.flexible_dual_grid_to_mesh": "01_raw_dual_grid",
    "after_decoder_fill_holes": "02_decoder_fill",
    "after_initial_simplify": "03_initial_simplify",
    "before_native_remesh": "04_export_fill",
    "cumesh.remeshing.remesh_narrow_band_dc": "05_remesh",
    "after_final_simplify": "06_final_simplify",
    "after_uv_unwrap": "07_uv_unwrap",
    "9.to_glb": "08_final_glb",
}
def projection(space, camera=None):
    camera = CAMERA if camera is None else camera
    pos = np.asarray(camera["position"], dtype=float)
    target = np.asarray(camera["focal"], dtype=float)
    forward = target - pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, camera["up"])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    factor = camera["full_size"] / (2 * camera["parallel_scale"])
    x0, y0, _, _ = camera["crop"]
    basis = np.stack([right * factor, -up * factor, forward])
    offset = np.array([camera["full_size"]/2-x0, camera["full_size"]/2-y0, 0.])
    offset[:2] -= basis[:2] @ target
    offset[2] = -forward @ pos
    if space == "upstream":
        basis = basis @ np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
    elif space != "glb":
        raise ValueError("Unknown coordinate space")
    return np.ascontiguousarray(np.column_stack([basis, offset]), dtype=np.float64)


def host(value, dtype):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(value, dtype=dtype)


class DepthRaster:
    def __init__(self, library=None):
        path = library or Path(__file__).with_name("libgeometry_depth.so")
        self.lib = ctypes.CDLL(str(path))
        self.raster = self.lib.raster_depth
        self.raster.argtypes = [
            np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"), ctypes.c_int64,
            np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS"), ctypes.c_int64,
            np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
            ctypes.c_int, ctypes.c_int]
        self.raster.restype = ctypes.c_int

    def layers(self, vertices, faces, views, max_local=120000):
        """Stream each face batch once across all calibrated views on CPU."""
        if (len(vertices.shape) != 2 or vertices.shape[1] != 3 or
                len(faces.shape) != 2 or faces.shape[1] != 3 or
                len(vertices)*12 > MAX_HOST_VERTEX_BYTES):
            raise ValueError("Invalid or oversized mesh")
        fn = self.lib.raster_layers
        i64 = ctypes.c_int64
        fn.argtypes = self.raster.argtypes + [
            ctypes.c_double, ctypes.c_double, self.raster.argtypes[5],
            self.raster.argtypes[2], i64, self.raster.argtypes[2], i64, ctypes.POINTER(i64)]
        fn.restype = ctypes.c_int
        verts = np.empty((len(vertices), 3), np.float32)
        for start in range(0, len(vertices), FACE_BATCH):
            verts[start:start+FACE_BATCH] = host(vertices[start:start+FACE_BATCH], np.float32)
        maps = []
        for matrix, w, h, near, far in views:
            if (matrix.shape != (3, 4) or not np.isfinite(matrix).all() or
                    not (0 < w <= 2048 and 0 < h <= 2048 and 0 <= near < far)):
                raise ValueError("Invalid view")
            maps.append((np.full((h, w), np.inf, np.float32),
                         np.full((h, w), np.inf, np.float32),
                         np.full((h, w), -1, np.int64), []))
        local = np.empty(FACE_BATCH, np.int64)
        totals = [0] * len(maps)
        for start in range(0, len(faces), FACE_BATCH):
            face = host(faces[start:start+FACE_BATCH], np.int64)
            for index, ((matrix, w, h, near, far), (first, second, hit, chunks)) in enumerate(zip(views, maps)):
                count = i64()
                status = fn(verts, len(verts), face, len(face), matrix, first, w, h, near, far,
                            second, hit, start, local, len(local), ctypes.byref(count))
                if status:
                    raise ValueError("Rasterizer rejected mesh: " + str(status))
                totals[index] += count.value
                if count.value and totals[index] <= max_local:
                    chunks.append(verts[face[local[:count.value]]])
        for (first, second, hit, chunks), total in zip(maps, totals):
            triangles = None if total > max_local else (
                np.concatenate(chunks) if chunks else np.empty((0, 3, 3), np.float32))
            yield first, second, hit, triangles, total

    def depth(self, vertices, faces, matrix, width=WIDTH, height=HEIGHT):
        if len(vertices.shape) != 2 or vertices.shape[1] != 3 or len(faces.shape) != 2 or faces.shape[1] != 3:
            raise ValueError("Expected Vx3 vertices and Fx3 faces")
        if len(vertices) * 3 * 4 > MAX_HOST_VERTEX_BYTES:
            raise ValueError("CPU vertex copy exceeds diagnostic limit")
        verts = host(vertices, np.float32)
        matrix = np.ascontiguousarray(matrix, dtype=np.float64)
        if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
            raise ValueError("Invalid projection")
        depth = np.full((height,width), np.inf, np.float32)
        # Chunking only the read-only CPU diagnostic, not model computations.
        for start in range(0,len(faces),FACE_BATCH):
            face = host(faces[start:start+FACE_BATCH], np.int64)
            status = self.raster(verts,len(verts),face,len(face),matrix,depth,width,height)
            if status:
                raise ValueError("Rasterizer rejected mesh: " + str(status))
        return depth


def save_depth(directory, label, depth, metadata):
    yy, xx = np.ogrid[:HEIGHT,:WIDTH]
    cx, cy = CAMERA["roi_center"]
    rx, ry = CAMERA["roi_radii"]
    roi = ((xx+.5-cx)/rx)**2 + ((yy+.5-cy)/ry)**2 <= 1
    finite = np.isfinite(depth)
    vals = depth[roi & finite]
    summary = dict(roi_pixels=int(roi.sum()), roi_hits=int((roi & finite).sum()),
                   roi_depth_percentiles=np.percentile(vals,[0,10,50,90,100]).tolist() if vals.size else [],
                   full_crop_hits=int(finite.sum()))
    # Fixed scale, not per-stage auto normalization; background magenta.
    gray = np.uint8(np.clip((4.0-np.where(finite,depth,4.0))/.8,0,1)*255)
    rgb = np.repeat(gray[...,None],3,axis=-1)
    rgb[~finite] = (220,30,160)
    image = Image.fromarray(rgb)
    ImageDraw.Draw(image).ellipse((cx-rx,cy-ry,cx+rx,cy+ry),outline=(255,170,0),width=2)
    np.savez_compressed(directory/(label+".npz"), depth=depth, roi=roi)
    image.save(directory/(label+".png"))
    (directory/(label+".json")).write_text(json.dumps({**metadata,**summary},indent=2))
    return summary


class GeometryDepthTrace:
    def __init__(self, directory, raster=None):
        self.directory = Path(directory)/"geometry-depth"
        self.directory.mkdir(exist_ok=True,parents=True)
        self.raster = raster or DepthRaster()
        self.captured = set()
        (self.directory/"camera.json").write_text(json.dumps(CAMERA,indent=2))

    def capture(self, stage, value):
        label = STAGES.get(stage)
        if not label or label in self.captured:
            return None
        if hasattr(value,"vertices") and hasattr(value,"faces"):
            vertices, faces = value.vertices, value.faces
        elif isinstance(value,(tuple,list)) and len(value)>=2:
            vertices, faces = value[:2]
        else:
            raise ValueError("Unsupported mesh representation")
        start = time.monotonic()
        space = "glb" if stage=="9.to_glb" else "upstream"
        depth = self.raster.depth(vertices,faces,projection(space))
        result = save_depth(self.directory,label,depth,dict(stage=stage,space=space,
                            vertices=len(vertices),faces=len(faces),elapsed_s=time.monotonic()-start))
        self.captured.add(label)
        return dict(label=label,**result)


def smoke_test():
    """Exercise the actual flat runtime import, default ctypes loader and disk output."""
    import tempfile
    raster = DepthRaster()
    v = np.array([[0, 0, 3], [4, 0, 3], [0, 4, 3]], dtype=np.float32)
    f = np.array([[0, 1, 2]], dtype=np.int32)
    matrix = np.column_stack([np.eye(3), np.zeros(3)])
    depth = raster.depth(v, f, matrix, 4, 4)
    if depth[0, 0] != 3 or not np.isinf(depth[3, 3]):
        raise RuntimeError("CPU depth rasterizer self-test failed")
    # Exercise default capture and both coordinate paths with actual files.
    with tempfile.TemporaryDirectory() as root:
        trace = GeometryDepthTrace(root, raster)
        for stage, label in STAGES.items():
            result = trace.capture(stage, (v, f))
            if result is None or result["label"] != label:
                raise RuntimeError("Missing depth capture: " + label)
            with np.load(trace.directory / (label + ".npz")) as stored:
                if stored["depth"].shape != (HEIGHT, WIDTH):
                    raise RuntimeError("Invalid depth artifact: " + label)
            for ext in (".png", ".json"):
                if not (trace.directory / (label + ext)).is_file():
                    raise RuntimeError("Missing depth artifact: " + label + ext)
    return True


def main():
    # Optional CPU reference check on the supplied original GLB.
    import argparse
    import trimesh
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--library",type=Path)
    args = parser.parse_args()
    mesh = trimesh.load(str(args.glb),force="mesh",process=False)
    trace = GeometryDepthTrace(args.output,DepthRaster(args.library))
    print(trace.capture("9.to_glb",mesh))


if __name__ == "__main__":
    main()
