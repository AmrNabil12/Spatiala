"""Opt-in, one-worker CUDA diagnostics. All persisted tensor descriptions are CPU metadata."""
from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import importlib
import inspect
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import uuid
from unittest.mock import patch

from PIL import Image

if __package__:
    from .device_memory import mark_profile_stage
else:
    from device_memory import mark_profile_stage

log = logging.getLogger(__name__)


def _smi():
    try:
        return subprocess.check_output(["nvidia-smi"], stderr=subprocess.STDOUT, text=True, timeout=8)
    except (OSError, subprocess.SubprocessError) as error:
        return str(error)


class MemoryProbe:
    def __init__(self, engine, directory, is_oom):
        self.p = engine._pipeline
        self.torch = engine._torch
        self.cuda = self.torch.cuda
        self.directory = directory
        self.is_oom = is_oom
        self.stack = []
        self.step = None
        self.failure = None
        self.seen_ops = set()
        self.owner = threading.get_ident()
        self.geometry_trace = os.getenv("SPATIALA_GEOMETRY_TRACE", "0") == "1"
        self.depth_trace = None
        self.evidence = None
        self.depth_requested = os.getenv("SPATIALA_GEOMETRY_DEPTH", "0") == "1"
        self.models = dict(self.p.models)
        for name in ("image_cond_model", "rembg_model"):
            helper = getattr(self.p, name, None)
            if helper is not None:
                self.models[name] = getattr(helper, "model", helper)

    def event(self, event, **data):
        print(json.dumps(dict(event=event, time=time.time(), **data), default=str),
              file=self.stream, flush=True)

    def facts(self, x, *, spatial=False):
        if isinstance(x, Image.Image):
            return dict(size=x.size, mode=x.mode)
        if isinstance(x, self.torch.Tensor):
            return dict(shape=list(x.shape), dtype=str(x.dtype), device=str(x.device))
        if hasattr(type(x), "feats"):
            f = self.facts(x.feats)
            f["tokens"] = x.feats.shape[0]
            if hasattr(type(x), "coords"):
                f["coords"] = list(x.coords.shape)
                cached = x.get_spatial_cache("shape")
                if cached is not None:
                    f["spatial_shape"] = list(cached)
                elif spatial and x.coords.shape[0]:
                    # Computing the vendor property allocates on CUDA and mutates its cache.
                    coords = x.coords.detach().cpu().numpy()
                    f["spatial_shape"] = (coords[:, 1:].max(axis=0) + 1).tolist()
                else:
                    f["spatial_shape"] = "see sampler input / not cached"
            return f
        if isinstance(x, dict):
            return {k: self.facts(v) for k, v in x.items() if k not in ("pred_x_t", "pred_x_0")}
        if isinstance(x, (tuple, list)):
            return [self.facts(v) for v in x[:8]]
        if isinstance(x, (int, float, str, bool)) or x is None:
            return x
        return type(x).__name__

    def residency(self):
        result = {}
        for name, module in self.models.items():
            sizes, seen = {}, set()
            for tensor in (*module.parameters(), *module.buffers()):
                storage = tensor.untyped_storage()
                key = (str(tensor.device), storage.data_ptr())
                if key in seen:
                    continue
                seen.add(key)
                group = f"{tensor.device}/{tensor.dtype}"
                sizes[group] = sizes.get(group, 0) + storage.nbytes()
            result[name] = sizes
        return result

    def stats(self):
        c = self.cuda
        free, total = c.mem_get_info()
        stats = c.memory_stats()
        return dict(allocated=c.memory_allocated(), reserved=c.memory_reserved(),
                    peak=c.max_memory_allocated(), peak_reserved=c.max_memory_reserved(),
                    free=free, total=total, inactive_split=stats.get("inactive_split_bytes.all.current"),
                    alloc_retries=stats.get("num_alloc_retries"), ooms=stats.get("num_ooms"))

    @staticmethod
    def merge(frame, stats):
        for key in ("peak", "peak_reserved"):
            frame[key] = max(frame[key], stats[key])

    def enter(self, name, data, detailed):
        # CUDA has one pair of peak counters per device. Transfer the old peak before
        # resetting, then fold every completed child back into its parent.
        self.cuda.synchronize()
        mark_profile_stage(name)
        stats = self.stats()
        if self.stack:
            self.merge(self.stack[-1], stats)
        self.cuda.reset_peak_memory_stats()
        frame = dict(name=name, peak=stats["allocated"], peak_reserved=stats["reserved"],
                     start=time.monotonic(), detailed=detailed)
        self.stack.append(frame)
        stats.update(peak=stats["allocated"], peak_reserved=stats["reserved"])
        self.event("enter", stage=name, step=self.step, mem=stats, data=data,
                   grad=self.torch.is_grad_enabled(), inference=self.torch.is_inference_mode_enabled(),
                   residency=self.residency() if detailed else None)
        return frame

    def leave(self, output=None, failed=False):
        frame = self.stack[-1]
        if not failed:
            self.cuda.synchronize()
        stats = self.stats()
        self.merge(frame, stats)
        self.stack.pop()
        if self.stack:
            self.merge(self.stack[-1], frame)
        stats.update(peak=frame["peak"], peak_reserved=frame["peak_reserved"])
        self.event("exit", stage=frame["name"], step=self.step, failed=failed, mem=stats,
                   elapsed=time.monotonic() - frame["start"], output=output,
                   residency=self.residency() if frame["detailed"] else None)
        mark_profile_stage(self.stack[-1]["name"] if self.stack else "post_generation_cleanup")

    def dump(self, error):
        if self.failure is not None or not self.is_oom(error):
            return
        self.failure = " / ".join(f["name"] for f in self.stack)
        def save(name, write):
            try:
                write(self.directory / name)
            except Exception as failure:
                log.warning("CUDA diagnostic %s unavailable: %s", name, failure)
        try:
            mem = self.stats()
        except RuntimeError:
            mem = {}
        self.event("oom", stage=self.failure, step=self.step, message=str(error), mem=mem)
        save("snapshot.pickle", lambda p: self.cuda.memory._dump_snapshot(str(p)))
        save("memory-summary.txt", lambda p: p.write_text(self.cuda.memory_summary()))
        save("traceback.txt", lambda p: p.write_text("".join(traceback.format_exception(
            type(error), error, error.__traceback__))))
        save("live-tensors.jsonl", self.live_tensors)
        save("nvidia-smi-oom.txt", lambda p: p.write_text(_smi()))

    def live_tensors(self, path):
        with path.open("w") as output:
            for obj in gc.get_objects():
                try:
                    if isinstance(obj, self.torch.Tensor) and obj.is_cuda:
                        print(json.dumps(dict(id=id(obj), storage=obj.untyped_storage().data_ptr(),
                                              **self.facts(obj))), file=output)
                except (ReferenceError, RuntimeError, TypeError):
                    continue

    @contextlib.contextmanager
    def stage(self, name, data=None, detailed=True):
        frame = self.enter(name, data, detailed)
        try:
            yield frame
            self.leave(frame.get("output"))
        except BaseException as error:
            try:
                self.dump(error)
                # A forward that raised never ran its normal post-hook.
                if any(item is frame for item in self.stack):
                    while self.stack[-1] is not frame:
                        self.leave(failed=True)
                    self.leave(failed=True)
            except Exception:
                log.exception("Failed to finish CUDA diagnostics")
            raise

    def capture_depth(self, stage, value):
        trace = getattr(self, "depth_trace", None)
        if trace is None:
            return
        try:
            result = trace.capture(stage, value)
            if result is not None:
                self.event("geometry_depth", stage=stage, **result)
                log.info("CPU depth captured: %s", result["label"])
        except Exception as error:
            log.warning("Depth trace unavailable at %s: %s", stage, error)
            self.event("warning", message=f"Depth trace unavailable at {stage}: {error}")

    def geometry_fingerprint(self, stage, value):
        """Read-only optional CPU hashes. No retained tensor, no GPU math/copy
        beyond device-to-host transfer. Never reject a generation on a hash."""
        self.capture_depth(stage, value)
        if not getattr(self, "geometry_trace", False):
            return
        try:
            if __package__:
                from .geometry_fingerprint import fingerprint_value
            else:
                from geometry_fingerprint import fingerprint_value
            self.event("geometry_fingerprint", stage=stage, value=fingerprint_value(value))
        except Exception as error:
            self.event("warning", message=f"Geometry fingerprint unavailable at {stage}: {error}")

    def call(self, name, fn, *args, **kwargs):
        with self.stage(name, self.facts((args, kwargs))) as frame:
            if name == "simplifying_mesh":
                self.geometry_fingerprint("before_initial_simplify", getattr(fn, "__self__", None))
            if self.evidence is not None and name == "5.decoder_upsample":
                self.evidence.sparse("cascade-low-latent",args[0])
            result = fn(*args, **kwargs)
            if self.evidence is not None:
                self.evidence.checkpoint(name,result)
            frame["output"] = self.facts(result)
            if name in ("1.preprocess", "2.condition", "3.sparse_structure", "5.decoder_upsample",
                        "7.texture", "8.shape_decode", "8.texture_decode", "8.decode_latent",
                        "pipeline.run", "9.to_glb"):
                self.geometry_fingerprint(name, result)
            elif name == "simplifying_mesh":
                self.geometry_fingerprint("after_initial_simplify", getattr(fn, "__self__", None))
            if name == "2.condition":
                frame["output"]["cond_tokens"] = result["cond"].shape[1]
            elif name == "3.sparse_structure":
                frame["output"]["coord_count"] = result.shape[0]
            return result

    def hook(self, cleanup, module, name):
        def before(mod, args):
            data = dict(inputs=self.facts(args))
            if hasattr(mod, "low_vram"):
                data["low_vram"] = mod.low_vram
            if hasattr(mod, "chunk_size"):
                data["chunk_size"] = mod.chunk_size
            frame=self.enter(name, data, name.startswith("forward."))
            if args and hasattr(args[0],"feats"):
                frame["input_rows"]=len(args[0].feats)
        def after(mod, args, output):
            if self.evidence is not None and name.startswith("decoder.shape_slat_decoder.") and "SparseResBlockC2S3d" in name:
                phase=self.decoder_phase()
                if phase:
                    self.evidence.subdivision(phase,int(name.split(".")[2]),output)
            self.leave(self.facts(output))
        cleanup.callback(module.register_forward_pre_hook(before).remove)
        cleanup.callback(module.register_forward_hook(after).remove)

    def decoder_phase(self):
        names={s["name"] for s in self.stack}
        if "5.decoder_upsample" in names:
            return "cascade"
        if "8.shape_decode" in names:
            return "shape"
        return None

    def dispatch(self, cleanup, mod, names):
        # Observe the callable actually invoked. A config string or installed wheel
        # alone does not establish that the failing stage used it.
        for name in names:
            original = getattr(mod, name, None)
            if not callable(original):
                continue
            def observed(*args, _fn=original, _name=name, **kw):
                if threading.get_ident() == self.owner:
                    label = next((s["name"] for s in reversed(self.stack)
                                  if s["name"].startswith(("sample.", "8.", "9.", "2.", "1.", "5."))), "job")
                    key = (label, mod.__name__, _name)
                    if key not in self.seen_ops:
                        self.seen_ops.add(key)
                        self.event("dispatch", stage=label, step=self.step, op=".".join(key[1:]))
                    if mod.__name__ in ("nvdiffrast.torch", "cumesh.remeshing",
                                        "trellis2.models.sc_vaes.fdg_vae"):
                        with self.stage(mod.__name__ + "." + _name, detailed=False):
                            if mod.__name__ == "cumesh.remeshing":
                                self.geometry_fingerprint("before_native_remesh", args[:2])
                            if mod.__name__ == "trellis2.models.sc_vaes.fdg_vae" and getattr(self, "depth_trace", None) is not None:
                                # Exact converter inputs, not a synthetic reconstructed mesh.
                                self.geometry_fingerprint("dual_grid_input_fields", args[:4])
                            result = _fn(*args, **kw)
                            if (mod.__name__ == "trellis2.models.sc_vaes.fdg_vae"
                                    and _name == "flexible_dual_grid_to_mesh"
                                    and os.getenv("SPATIALA_DUAL_GRID_ROI", "0") == "1"
                                    and not getattr(self, "roi_captured", False)):
                                try:
                                    if __package__:
                                        from .dual_grid_roi import capture
                                    else:
                                        from dual_grid_roi import capture
                                    evidence = capture(self.directory, _fn, args, kw, result)
                                    self.roi_captured = True
                                    self.event("dual_grid_roi", **evidence)
                                    log.info("CPU dual-grid ROI captured: %s", evidence)
                                except Exception as error:
                                    self.event("warning", message=f"Dual-grid ROI unavailable: {error}")
                                    log.warning("Dual-grid ROI unavailable: %s", error)
                            if mod.__name__ in ("cumesh.remeshing", "trellis2.models.sc_vaes.fdg_vae"):
                                self.geometry_fingerprint(mod.__name__ + "." + _name, result)
                            return result
                if (self.evidence is not None and threading.get_ident()==self.owner
                        and mod.__name__=="trellis2.modules.sparse.conv.conv_flex_gemm"
                        and _name=="sparse_submanifold_conv3d" and self.decoder_phase()):
                    block=next((s for s in reversed(self.stack) if s["name"].startswith("decoder.shape_slat_decoder.")),None)
                    result=_fn(*args,**kw)
                    if block is not None:
                        level=int(block["name"].split(".")[2])
                        if "SparseResBlockC2S3d" in block["name"] and len(args[1])!=block.get("input_rows"):
                            level+=1
                        self.evidence.conv(self.decoder_phase(),level,args,result,block["name"])
                    return result
                return _fn(*args, **kw)
            cleanup.enter_context(patch.object(mod, name, observed))

    def cascade(self, original, *args, **kwargs):
        # Three phases share one upstream method including quantization and model
        # transfers. Trace only its two source boundaries on this inference thread.
        if sys.gettrace() is not None:
            self.event("warning", message="Debugger active: cascade line boundaries unavailable")
            return self.call("cascade", original, *args, **kwargs)
        source, start = inspect.getsourcelines(original)
        marks = {}
        for marker, label in [("# Upsample", "5.upsample_quantize"), ("# Sample structured latent", "6.shape.high")]:
            i = next(i for i, line in enumerate(source) if line.strip() == marker)
            marks[start + i + 1] = label
        def local(frame, event, arg):
            if event == "line" and frame.f_lineno in marks:
                self.leave()
                metadata = {k: frame.f_locals[k] for k in ("resolution", "lr_resolution", "hr_resolution",
                            "max_num_tokens", "num_tokens") if k in frame.f_locals}
                if "num_tokens" in metadata:
                    metadata["under_budget"] = metadata["num_tokens"] < metadata["max_num_tokens"]
                    metadata["resolution_reduced"] = metadata["hr_resolution"] < metadata["resolution"]
                if "coords" in frame.f_locals:
                    metadata["coords"] = self.facts(frame.f_locals["coords"])
                label=marks.pop(frame.f_lineno)
                if self.evidence is not None and label=="6.shape.high":
                    self.evidence.save("cascade-quantized-coords",dict(coords=frame.f_locals["coords"]),
                                       **{k:v for k,v in metadata.items() if k!="coords"})
                self.enter(label, metadata, True)
            return local
        def trace(frame, event, arg):
            return local if frame.f_code is original.__func__.__code__ else None
        with self.stage("cascade"):
            self.enter("4.shape.low", self.facts(args), True)
            try:
                sys.settrace(trace)
                result = original(*args, **kwargs)
            finally:
                sys.settrace(None)
            self.leave()
            self.geometry_fingerprint("cascade_result", result)
            if self.evidence is not None:
                self.evidence.checkpoint("cascade_result",result)
            return result

    def instrument(self, cleanup):
        p = self.p
        def wrap(obj, name, wrapper):
            original = getattr(obj, name)
            cleanup.enter_context(patch.object(obj, name, functools.partial(wrapper, original)))

        for method, label in (("preprocess_image", "1.preprocess"), ("get_cond", "2.condition"),
                              ("sample_sparse_structure", "3.sparse_structure"),
                              ("sample_shape_slat", "shape.direct"), ("sample_tex_slat", "7.texture"),
                              ("decode_latent", "8.decode_latent"), ("decode_shape_slat", "8.shape_decode"),
                              ("decode_tex_slat", "8.texture_decode")):
            wrap(p, method, functools.partial(self.call, label))
        wrap(p, "sample_shape_slat_cascade", self.cascade)
        wrap(p.models["shape_slat_decoder"], "upsample", functools.partial(self.call, "5.decoder_upsample"))

        # Bracket the external allocator handoff on the profiled generation thread.
        from trellis2.representations.mesh.base import Mesh
        original_fill = Mesh.fill_holes

        def at_decode_boundary():
            return threading.get_ident() == self.owner and self.stack and self.stack[-1]["name"] == "8.decode_latent"

        def release_cache(fn, *args, **kwargs):
            if at_decode_boundary():
                with self.stage("8.release_cache_before_cumesh", detailed=False):
                    return fn(*args, **kwargs)
            return fn(*args, **kwargs)

        @functools.wraps(original_fill)
        def fill(mesh, *args, **kwargs):
            if at_decode_boundary():
                with self.stage("8.fill_holes", detailed=False):
                    self.geometry_fingerprint("before_decoder_fill_holes", mesh)
                    result = original_fill(mesh, *args, **kwargs)
                    self.geometry_fingerprint("after_decoder_fill_holes", mesh)
                    return result
            return original_fill(mesh, *args, **kwargs)

        # Observe final simplification before UV cleanup. CuMesh.read may
        # allocate GPU output tensors: limit this optional read to 96 MiB
        # and require ample device and PyTorch budget headroom.
        if getattr(self, "depth_trace", None) is not None:
            import cumesh
            original_simplify = cumesh.CuMesh.simplify
            original_uv = cumesh.CuMesh.uv_unwrap

            def exporting():
                return threading.get_ident() == self.owner and any(
                    f["name"] == "9.to_glb" for f in self.stack)

            @functools.wraps(original_simplify)
            def simplify(mesh, *args, **kw):
                result = original_simplify(mesh, *args, **kw)
                if exporting():
                    try:
                        # Conservative 8 bytes per coordinate/index.
                        size = 24 * (mesh.num_vertices + mesh.num_faces)
                        free, _ = self.cuda.mem_get_info()
                        reserved = self.cuda.memory_reserved()
                        budget = 48_000_000_000 if os.getenv("SPATIALA_GPU_TIER") == "48" else 23_000_000_000
                        if size > 96*1024**2 or min(free, budget-reserved) < 1024**3 + size:
                            self.event("warning", message="Final simplify depth skipped: conservative read headroom limit")
                        else:
                            self.geometry_fingerprint("after_final_simplify", mesh.read())
                    except Exception as error:
                        self.event("warning", message=f"Final simplify depth unavailable: {error}")
                return result

            @functools.wraps(original_uv)
            def uv(mesh, *args, **kw):
                result = original_uv(mesh, *args, **kw)
                if exporting():
                    self.geometry_fingerprint("after_uv_unwrap", result[:2])
                return result

            cleanup.enter_context(patch.object(cumesh.CuMesh, "simplify", simplify))
            cleanup.enter_context(patch.object(cumesh.CuMesh, "uv_unwrap", uv))

        wrap(self.cuda, "empty_cache", release_cache)
        cleanup.enter_context(patch.object(Mesh, "fill_holes", fill))

        def sample(fn, model, noise, *args, **kw):
            name = next(k for k, v in p.models.items() if v is model)
            data = dict(noise=self.facts(noise, spatial=True), args=self.facts(kw))
            with self.stage("sample." + name, data):
                self.step = 0
                try:
                    return fn(model, noise, *args, **kw)
                finally:
                    self.step = None
        def step_once(fn, *args, **kw):
            self.step += 1
            with self.stage(f"step.{self.step}", detailed=False):
                return fn(*args, **kw)
        for sampler in (p.sparse_structure_sampler, p.shape_slat_sampler, p.tex_slat_sampler):
            wrap(sampler, "sample", sample)
            wrap(sampler, "sample_once", step_once)
        for name, module in p.models.items():
            self.hook(cleanup, module, "forward." + name)
        for i, block in enumerate(getattr(p.models.get("shape_slat_flow_model_1024"), "blocks", ())):
            self.hook(cleanup, block, "block." + str(i))
        for decoder_name in ("shape_slat_decoder", "tex_slat_decoder"):
            decoder = p.models.get(decoder_name)
            for i, stage in enumerate(getattr(decoder, "blocks", ())):
                for j, block in enumerate(stage):
                    self.hook(cleanup, block, f"decoder.{decoder_name}.{i}.{j}.{type(block).__name__}")
        # Seven-channel pre-activation field and sampled LayerNorm evidence.
        # Hooks retain no activation tensors and are inert on ordinary jobs.
        def raw_field(mod,args,result):
            if self.evidence is not None and self.decoder_phase()=="shape":
                self.evidence.final_field(result)
        shape_decoder=p.models["shape_slat_decoder"]
        cleanup.callback(shape_decoder.output_layer.register_forward_hook(raw_field).remove)
        def norm_hook(name):
            def observe(mod,args,result):
                phase=self.decoder_phase()
                if self.evidence is not None and phase:
                    self.evidence.norm(phase,name,mod,args,result)
            return observe
        for name,module in shape_decoder.named_modules():
            if isinstance(module,self.torch.nn.LayerNorm):
                cleanup.callback(module.register_forward_hook(norm_hook(name)).remove)

        # DINOv3 invokes individual layers directly, bypassing model.forward.
        if hasattr(self.models["image_cond_model"], "layer"):
            self.hook(cleanup, self.models["image_cond_model"].layer[0], "forward.dino_layer0")
        if "rembg_model" in self.models:
            self.hook(cleanup, self.models["rembg_model"], "forward.rembg")

        from trellis2.modules.attention import config as dense
        from trellis2.modules.sparse import config as sparse
        self.event("backends", dense=dense.BACKEND, sparse=sparse.ATTN, convolution=sparse.CONV)
        modules = {"trellis2.modules.attention.full_attn": ["_naive_sdpa"],
                   "trellis2.models.sc_vaes.fdg_vae": ["flexible_dual_grid_to_mesh"],
                   "nvdiffrast.torch": ["rasterize", "interpolate"],
                   "cumesh.remeshing": ["remesh_narrow_band_dc"]}
        if sparse.CONV == "flex_gemm":
            modules["trellis2.modules.sparse.conv.conv_flex_gemm"] = ["sparse_submanifold_conv3d"]
            modules["flex_gemm.kernels.cuda"] = [
                "neighbor_map_post_process_for_masked_implicit_gemm_1",
                "neighbor_map_post_process_for_masked_implicit_gemm_1_no_bwd",
            ]
        for backend in {dense.BACKEND, sparse.ATTN}:
            if backend in {"flash_attn", "flash_attn_3"}:
                mod = "flash_attn" if backend == "flash_attn" else "flash_attn_interface"
                modules[mod] = ["flash_attn_" + prefix + suffix + "_func"
                                for prefix in ("", "varlen_") for suffix in ("qkvpacked", "kvpacked")]
                modules[mod] += ["flash_attn_func", "flash_attn_varlen_func"]
            elif backend == "sdpa":
                modules["torch.nn.functional"] = ["scaled_dot_product_attention"]
            elif backend == "xformers":
                modules["xformers.ops"] = ["memory_efficient_attention"]
        for mod, names in modules.items():
            try:
                self.dispatch(cleanup, importlib.import_module(mod), names)
            except ImportError as error:
                self.event("import_error", module=mod, message=str(error))


@contextlib.contextmanager
def profile_job(engine, parent, params, is_oom, honor_env=True):
    directory = Path(os.getenv("SPATIALA_MEM_DIR", str(parent)) if honor_env else parent) / ("profile-" + uuid.uuid4().hex)
    directory.mkdir(parents=True)
    probe = MemoryProbe(engine, directory, is_oom)
    with contextlib.ExitStack() as cleanup:
        probe.stream = cleanup.enter_context((directory / "events.jsonl").open("w"))
        (directory / "nvidia-smi-before.txt").write_text(_smi())
        keys = ["ATTN_BACKEND", "SPARSE_ATTN_BACKEND", "SPARSE_CONV_BACKEND", "SPARSE_DEBUG", "ATTN_DEBUG",
                "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "CUDA_VISIBLE_DEVICES", "SPATIALA_REVISION",
                "SPATIALA_MEMORY_ONLY", "SPATIALA_RELEASE_UPSAMPLE_CACHE",
                "SPATIALA_GEOMETRY_TRACE", "FLEX_GEMM_AUTOTUNE_CACHE_PATH",
                "SPATIALA_VANILLA_EXPORT", "SPATIALA_GEOMETRY_DEPTH", "SPATIALA_DUAL_GRID_ROI"]
        from trellis2.models.sc_vaes.fdg_vae import flexible_dual_grid_to_mesh
        mesh_source = Path(flexible_dual_grid_to_mesh.__code__.co_filename)
        probe.event("environment", mesh_converter_sha256=hashlib.sha256(mesh_source.read_bytes()).hexdigest(),
                    mesh_converter_path=str(mesh_source), torch=probe.torch.__version__, cuda=probe.torch.version.cuda,
                    gpu=probe.cuda.get_device_name(), pid=os.getpid(), model=engine.model_id,
                    params=params.model_dump(), low_vram=engine.low_vram, allocator=probe.cuda.get_allocator_backend(),
                    env={k: os.getenv(k) for k in keys}, config=getattr(probe.p, "_pretrained_args", {}),
                    source={m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                            for m in [inspect.getmodule(type(probe.p)), inspect.getmodule(type(engine))]},
                    model_dtypes={k: str(getattr(v, "dtype", None)) for k, v in probe.models.items()})
        if probe.geometry_trace:
            try:
                if __package__:
                    from .geometry_fingerprint import runtime_provenance
                else:
                    from geometry_fingerprint import runtime_provenance
                probe.event("geometry_runtime", **runtime_provenance())
            except Exception as error:
                probe.event("warning", message=f"Runtime provenance unavailable: {error}")
        try:
            probe.cuda.memory._record_memory_history(max_entries=50000)
            cleanup.callback(probe.cuda.memory._record_memory_history, enabled=None)
        except (AttributeError, RuntimeError, TypeError) as error:
            probe.event("warning", message=f"Memory history unavailable: {error}")
        if probe.depth_requested:
            try:
                if __package__:
                    from .geometry_depth import GeometryDepthTrace
                else:
                    from geometry_depth import GeometryDepthTrace
                probe.depth_trace = GeometryDepthTrace(directory)
                log.info("CPU geometry depth trace enabled: %s", probe.depth_trace.directory)
            except Exception as error:
                log.error("Depth trace initialization failed: %s", error)
                probe.event("warning", message=f"Depth trace initialization failed: {error}")
        probe.instrument(cleanup)
        log.info("CUDA memory profile: %s", directory)
        with probe.stage("job"):
            yield probe
