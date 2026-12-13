"""Lightweight, job-scoped observer for the remeshed cascade. No replay or CUDA math."""
from contextlib import contextmanager, ExitStack
from functools import wraps
import hashlib
import os
from pathlib import Path
import threading
import time
from unittest.mock import patch
import uuid

import numpy as np
from PIL import Image

if __package__:
    from .cavity_depth import CavityTrace, encode
    from .device_memory import mark_profile_stage
    from .geometry_fingerprint import runtime_provenance
    from .memory_probe import _smi
else:
    from cavity_depth import CavityTrace, encode
    from device_memory import mark_profile_stage
    from geometry_fingerprint import runtime_provenance
    from memory_probe import _smi


EXPECTED = """environment input preprocess condition_512 condition_1024 sparse_structure
shape_low shape_high converter_fields raw_dual_grid before_decoder_fill after_decoder_fill
before_initial_simplify after_initial_simplify before_export_fill after_export_fill
before_remesh after_remesh before_final_simplify after_final_simplify
before_remove_degenerate_faces after_remove_degenerate_faces after_uv_unwrap serialized_glb""".split()


class HostRows:
    """Read slices of native buffers directly to the host without CuMesh.read()."""
    def __init__(self, mesh, faces):
        self.reader = mesh.cu_mesh.spatiala_host_rows
        self.faces = faces
        self.shape = (mesh.num_faces if faces else mesh.num_vertices, 3)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        start, stop, step = key.indices(len(self))
        if step != 1 or not 0 < stop-start <= 262144:
            raise ValueError("Invalid snapshot slice")
        value = self.reader(self.faces, start, stop-start)
        if value.is_cuda or tuple(value.shape) != (stop-start, 3):
            raise ValueError("Invalid host snapshot result")
        return value


def digest(tensor):
    import torch
    sha = hashlib.sha256()
    step = max(1, 4194304 // max(1, tensor[0].numel()*tensor.element_size())) if len(tensor) else 1
    for block in range(0, len(tensor), step):
        data = tensor[block:block+step].detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        sha.update(memoryview(data.numpy()))
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), sha256=sha.hexdigest())


class Observer:
    failure = None

    def __init__(self, trace, cuda):
        self.trace = trace
        self.cuda = cuda
        self.owner = threading.get_ident()
        self.stack = []
        self.events = []
        self.export_mesh = None
        self.pending_fill = False
        self.crops = []
        self.low_grid = 32
        self.cascade_start = None

    def record(self, name, fn, *args, **kwargs):
        row = self.trace.capture(name, fn, *args, **kwargs)
        if self.events and not name.startswith("before_"):
            row["operator"] = self.events[-1]["stage"]
            row["operator_s"] = self.events[-1]["elapsed_s"]
        if self.cuda is not None:
            try:
                free, total = self.cuda.mem_get_info()
                row["device_used_bytes"] = total-free
            except RuntimeError as error:
                row.setdefault("incomplete", []).append(str(error)[:200])
        return row

    def existing(self, name, value):
        return self.record(name, self.trace.snapshot, value)

    def native(self, name, mesh):
        def snapshot(row):
            row.update(vertices=mesh.num_vertices, faces=mesh.num_faces)
            if (mesh.num_vertices+mesh.num_faces)*12 > 96*1024**2:
                raise ValueError("Native host snapshot exceeds 96 MiB")
            self.trace.snapshot(row, (HostRows(mesh, False), HostRows(mesh, True)))
        return self.record(name, snapshot)

    def sparse(self, row, coords, grid, feats=None, fields=None):
        row.update(grid=int(grid), count=len(coords), coords=digest(coords), occupancy={})
        if feats is not None:
            row["latent"] = digest(feats)
        selected = []
        total = 0
        cameras = [(v, v.matrix("upstream"), masks) for v, masks in
                   zip(self.trace.config.views, self.trace.masks)]
        for start in range(0, len(coords), 65536):
            chunk = slice(start, start+65536)
            xyz = coords[chunk, -3:].detach().cpu().numpy()
            world = (xyz+.5)/grid-.5
            local = np.zeros(len(xyz), bool)
            for v, matrix, masks in cameras:
                x, y, z = (world @ matrix[:, :3].T + matrix[:, 3]).T
                w, h = v.size
                valid = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z >= v.near) & (z <= v.far)
                local |= valid
                ix, iy = x[valid].astype(int), y[valid].astype(int)
                for key, mask in masks.items():
                    label = v.name+"."+key
                    counts = row["occupancy"]
                    counts[label] = counts.get(label, 0) + int(mask[iy, ix].sum())
            if fields and local.any():
                total += int(local.sum())
                if total <= 100000:
                    selected.append([xyz[local]] + [t[chunk].detach().cpu().float().numpy()[local] for t in fields])
        if fields:
            row["local_cells"] = total
            if total > 100000:
                row["incomplete"] = ["local converter field limit"]
            elif selected:
                self.trace.arrays("converter.npz", **{
                    key: np.concatenate(parts) for key, parts in
                    zip(("coords", "offset", "intersected", "quad_lerp"), zip(*selected))})

    def picture(self, row, image, label):
        self.trace.image(label+".png", image)
        row.update(size=list(image.size), mode=image.mode,
                   pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest())
        if label == "processed":
            row["crops"] = self.crops
            if not self.crops:
                row["incomplete"] = ["crop not observed"]

    def invoke(self, label, fn, *args, **kw):
        self.stack.append(label)
        start = time.monotonic()
        try:
            mark_profile_stage(label)
            result = fn(*args, **kw)
            if self.cuda is not None:
                self.cuda.synchronize()
            return result
        except BaseException:
            if not self.failure:
                self.failure = " / ".join(self.stack)
            raise
        finally:
            self.events.append(dict(stage=label, elapsed_s=time.monotonic()-start, time=time.time()))
            self.stack.pop()
            mark_profile_stage(self.stack[-1] if self.stack else "generation")

    def call(self, label, fn, *args, **kw):
        if label == "pipeline.run":
            self.record("input", self.picture, args[0], "decoded")
        if label == "simplifying_mesh":
            self.existing("before_initial_simplify", fn.__self__)
        if label == "9.to_glb":
            self.export_mesh = None
        result = self.invoke(label, fn, *args, **kw)
        if label == "simplifying_mesh":
            self.existing("after_initial_simplify", fn.__self__).update(target=args[0])
        elif label == "exporting_glb":
            self.record("serialized_glb", self.trace.serialized, Path(args[0]))
        return result

    def observe(self, label, fn, *args, **kw):
        if threading.get_ident() != self.owner:
            return fn(*args, **kw)
        if label == "crop":
            if "preprocess" in self.stack:
                box = args[1] if len(args) > 1 else kw.get("box")
                if box is not None:
                    self.crops.append(dict(size=list(args[0].size), box=list(map(float, box))))
            return fn(*args, **kw)
        if label.startswith("cu."):
            if ((label == "cu.fill_holes" and "decoder_fill" in self.stack)
                    or (label == "cu.simplify" and "simplifying_mesh" in self.stack)):
                name = "decoder_native_fill" if label == "cu.fill_holes" else "initial_native_simplify"
                mesh = args[0]
                before = (mesh.num_vertices, mesh.num_faces)
                result = self.invoke(name, fn, *args, **kw)
                self.events[-1].update(before=before, after=(mesh.num_vertices, mesh.num_faces),
                                       max_hole_perimeter=kw.get("max_hole_perimeter"))
                return result
            if "9.to_glb" not in self.stack:
                return fn(*args, **kw)
            return self.export(label[3:], fn, *args, **kw)
        if label == "decoder_fill":
            self.existing("before_decoder_fill", args[0])
        elif label == "remesh":
            row = self.existing("before_remesh", args)
            row.update({key: kw[key] for key in ("resolution", "band", "project_back", "scale") if key in kw})
        elif label == "cascade":
            self.cascade_start = time.monotonic()
        elif label == "upsample" and "cascade" in self.stack:
            low = args[0]
            elapsed = time.monotonic()-self.cascade_start
            self.record("shape_low", self.sparse, low.coords, self.low_grid, low.feats).update(
                operator="cascade_to_upsample", operator_s=elapsed)
        elif label == "sparse_structure":
            self.low_grid = args[1]
        result = self.invoke(label, fn, *args, **kw)
        if label == "preprocess":
            self.record(label, self.picture, result, "processed")
        elif label == "condition":
            self.record("condition_"+str(args[1]), lambda r: r.update(
                resolution=args[1], conditioning=digest(result["cond"])))
        elif label == "sparse_structure":
            self.record(label, self.sparse, result, self.low_grid)
        elif label == "cascade":
            latent, grid = result
            self.record("shape_high", self.sparse, latent.coords, grid//16, latent.feats).update(
                decoded_resolution=grid)
        elif label == "converter":
            self.existing("raw_dual_grid", result)
            self.record("converter_fields", self.sparse, args[0], kw["grid_size"], fields=args[1:4])
        elif label == "decoder_fill":
            row = self.existing("after_decoder_fill", args[0])
            row["native_fill_observed"] = any(e["stage"] == "decoder_native_fill" for e in self.events)
        elif label == "remesh":
            self.existing("after_remesh", result)
        return result

    def export(self, method, fn, mesh, *args, **kw):
        label = "cu."+method
        if method == "init":
            if self.export_mesh is None:
                self.export_mesh = id(mesh)
                self.existing("before_export_fill", args)
            elif self.export_mesh == id(mesh):
                self.existing("before_final_simplify", args)
            return self.invoke(label, fn, mesh, *args, **kw)
        if self.export_mesh != id(mesh):
            return fn(mesh, *args, **kw)
        if method == "read":
            result = fn(mesh, *args, **kw)
            if self.pending_fill:
                self.pending_fill = False
                self.existing("after_export_fill", result)
            return result
        if method == "fill_holes":
            result = self.invoke(label, fn, mesh, *args, **kw)
            self.pending_fill = True
            self.events[-1]["max_hole_perimeter"] = kw.get("max_hole_perimeter")
            return result
        if method == "uv_unwrap":
            result = self.invoke(label, fn, mesh, *args, **kw)
            self.existing("after_uv_unwrap", result)
            return result
        stage = "final_simplify" if method == "simplify" else method
        if method != "simplify":
            self.native("before_"+stage, mesh)
        result = self.invoke(label, fn, mesh, *args, **kw)
        row = self.native("after_"+stage, mesh)
        if method == "simplify":
            row["target"] = args[0] if args else kw.get("target_num_faces")
        return result

    def install(self, cleanup, pipeline, mesh, cu, remeshing, decoder):
        def wrap(obj, method, name):
            original = getattr(obj, method)
            @wraps(original)
            def observed(*args, **kw):
                return self.observe(name, original, *args, **kw)
            cleanup.enter_context(patch.object(obj, method, observed))

        wrap(Image.Image, "crop", "crop")
        wrap(pipeline, "preprocess_image", "preprocess")
        wrap(pipeline, "get_cond", "condition")
        wrap(pipeline, "sample_sparse_structure", "sparse_structure")
        wrap(pipeline, "sample_shape_slat_cascade", "cascade")
        wrap(pipeline.models["shape_slat_decoder"], "upsample", "upsample")
        wrap(decoder, "flexible_dual_grid_to_mesh", "converter")
        wrap(mesh, "fill_holes", "decoder_fill")
        wrap(remeshing, "remesh_narrow_band_dc", "remesh")
        for method in ("init", "fill_holes", "read", "simplify", "uv_unwrap", "remove_degenerate_faces",
                       "remove_duplicate_faces", "repair_non_manifold_edges", "remove_small_connected_components",
                       "remove_unreferenced_vertices", "remove_non_manifold_faces", "unify_face_orientations"):
            if hasattr(cu, method):
                wrap(cu, method, "cu."+method)


@contextmanager
def cavity_job(engine, parent, config, identity):
    import cumesh
    from trellis2.models.sc_vaes import fdg_vae
    from trellis2.representations.mesh.base import Mesh
    from trellis2.modules.attention import config as dense
    from trellis2.modules.sparse import config as sparse
    directory = Path(parent)/("profile-"+uuid.uuid4().hex)
    trace = CavityTrace(directory, config, identity)
    test2 = os.getenv('SPATIALA_CAVITY_TEST2') == '1'
    if test2:
        if __package__:
            from .cavity_upstream import UpstreamObserver
        else:
            from cavity_upstream import UpstreamObserver
        probe = UpstreamObserver(trace, engine._torch.cuda)
    else:
        probe = Observer(trace, engine._torch.cuda)

    def environment(row):
        keys = ("SPATIALA_MEMORY_ONLY", "SPATIALA_RELEASE_UPSAMPLE_CACHE", "SPATIALA_1536_SPARSE_SDPA",
                "SPATIALA_GPU_TIER", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "SPATIALA_VANILLA_EXPORT")
        hub = Path(os.environ.get("HF_HOME", "/runpod-volume/hf_cache"))/"hub"
        row.update(runtime_provenance(), gpu=probe.cuda.get_device_name(), model=engine.model_id,
                   cuda=engine._torch.version.cuda, low_vram=engine.low_vram, dense=dense.BACKEND,
                   sparse=sparse.ATTN, convolution=sparse.CONV, allocator=probe.cuda.get_allocator_backend(),
                   env={key: os.getenv(key) for key in keys}, cached_revisions={
                       p.parents[1].name: p.read_text().strip() for p in hub.glob("models--*/refs/main")
                       if p.stat().st_size <= 64 and p.parents[1].name in {
                           "models--microsoft--TRELLIS.2-4B", "models--facebook--dinov3-vitl16-pretrain-lvd1689m",
                           "models--briaai--RMBG-2.0"}})
        trace.save("nvidia-smi.txt", _smi().encode())

    probe.record("environment", environment)
    try:
        with ExitStack() as cleanup:
            probe.install(cleanup, engine._pipeline, Mesh, cumesh.CuMesh, cumesh.remeshing, fdg_vae)
            yield probe
    finally:
        trace.save("events.jsonl", b"".join(encode(e)+b"\n" for e in probe.events), report=True)
        if test2:
            probe.finish_upstream()
        trace.finish(EXPECTED + (['upstream_evidence'] if test2 else []))
