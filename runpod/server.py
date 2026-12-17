"""FastAPI worker serving the unmodified Microsoft TRELLIS.2 pipeline and exporter."""
from __future__ import annotations

import gc
import hashlib
import inspect
import io
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager, nullcontext
from unittest.mock import patch
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True" if os.name != "nt" else "garbage_collection_threshold:0.8")

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

log = logging.getLogger("trellis2.server")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper(), format="%(asctime)s %(levelname)s [%(name)s] %(message)s")

_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_IDEMPOTENCY_KEY_RE = re.compile(r"^[0-9a-f]{32}$")
PipelineType = Literal["512", "1024", "1024_cascade", "1536_cascade"]
DEFAULT_MODEL_ID = "microsoft/TRELLIS.2-4B"
MAX_RETAINED_JOBS = int(os.environ.get("MAX_RETAINED_JOBS", "20"))

class GenerationParams(BaseModel):
    """Validated parameters for TRELLIS.2 generation and GLB post-processing."""
    model_config = {'extra': 'forbid'}

    pipeline_type: PipelineType = "1024_cascade"
    seed: int = 42
    decimation_target: int = Field(default=300_000, ge=1_000, le=2_000_000)
    texture_size: int = Field(default=2048, ge=512, le=4096)
    remesh: bool = True
    remesh_band: float = Field(default=1.0, ge=0.0)
    remesh_project: float = Field(default=0.0, ge=0.0, le=1.0)
    preprocess_image: bool = True
    extension_webp: bool = False


def parse_generation_params(
    pipeline_type: PipelineType = Form("1024_cascade"),
    seed: int = Form(42),
    decimation_target: int = Form(300_000, ge=1_000, le=2_000_000),
    texture_size: int = Form(2048, ge=512, le=4096),
    remesh: bool = Form(True),
    remesh_band: float = Form(1.0, ge=0.0),
    remesh_project: float = Form(0.0, ge=0.0, le=1.0),
    preprocess_image: bool = Form(True),
    extension_webp: bool = Form(False),
) -> GenerationParams:
    """FastAPI dependency parsing multipart form fields into GenerationParams."""
    return GenerationParams(
        pipeline_type=pipeline_type,
        seed=seed,
        decimation_target=decimation_target,
        texture_size=texture_size,
        remesh=remesh,
        remesh_band=remesh_band,
        remesh_project=remesh_project,
        preprocess_image=preprocess_image,
        extension_webp=extension_webp,
    )


class InferenceEngine(Protocol):
    """Engine interface used by endpoints and job workers."""

    status: str
    stage: str
    error: str | None
    model_id: str
    gpu_name: str | None
    vram_gb: float | None
    low_vram: bool | None

    def start_loading(self) -> None: ...
    def health_info(self) -> dict[str, Any]: ...
    def generate_glb(self, image: Image.Image, params: GenerationParams, out_path: Path) -> Path: ...


def _exception_chain(exc: BaseException):
    pending, seen = [exc], set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend(e for e in (current.__context__, current.__cause__) if e is not None)


def _is_oom_like(exc: BaseException) -> bool:
    for error in _exception_chain(exc):
        message = str(error).lower()
        if (isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError"
                or "out of memory" in message or "cudaerrormemoryallocation" in message):
            return True
    return False


def _pipeline_oom_stage(exc: BaseException) -> str | None:
    """Identify a decoder from its traceback without instrumenting successful jobs."""
    pipeline = "trellis2.pipelines.trellis2_image_to_3d"
    stages = {
        (pipeline, "decode_shape_slat"): "8.shape_decode",
        (pipeline, "decode_tex_slat"): "8.texture_decode",
    }
    decoder = None
    for error in _exception_chain(exc):
        for frame, _ in traceback.walk_tb(error.__traceback__):
            key = (frame.f_globals.get("__name__"), frame.f_code.co_name)
            if key == ("o_voxel.convert.flexible_dual_grid", "flexible_dual_grid_to_mesh"):
                return "8.shape_decode / flexible_dual_grid_to_mesh"
            if decoder is None:
                decoder = stages.get(key)
    return decoder


def _clear_oom_traceback_frames(exc: BaseException) -> None:
    for error in _exception_chain(exc):
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)


class GenerationMemoryError(RuntimeError):
    """Report the original failing stage through both worker endpoints."""


@contextmanager
def sparse_structure_attention(pipeline, pipeline_type, *, enabled=True):
    """Use SDPA Math only for the 1536 sparse-flow sampler, under the GPU lock."""
    if not enabled or pipeline_type != "1536_cascade":
        yield
        return
    setting = os.getenv("SPATIALA_1536_SPARSE_SDPA", "1")
    if setting not in ("0", "1"):
        raise ValueError("SPATIALA_1536_SPARSE_SDPA must be 0 or 1")
    if setting == "0":
        yield
        return
    sampler = pipeline.sparse_structure_sampler
    original = sampler.sample

    def sample(*args, **kwargs):
        from torch.nn.attention import sdpa_kernel, SDPBackend
        from trellis2.modules.attention import config as attention
        from trellis2.modules.sparse import config as sparse_config

        previous = attention.BACKEND
        if previous != "flash_attn" or sparse_config.ATTN != "flash_attn":
            raise RuntimeError("1536 sparse SDPA requires original dense/sparse FlashAttention settings")
        log.info("1536 cascade: SDPA Math enabled only for sparse-structure flow sampler")
        attention.BACKEND = "sdpa"
        try:
            with sdpa_kernel(SDPBackend.MATH):
                return original(*args, **kwargs)
        finally:
            attention.BACKEND = previous
            log.info("1536 cascade: original dense/sparse FlashAttention restored")

    with patch.object(sampler, "sample", sample):
        yield


# Diagnostic-only math SDPA. Keep each original variable-length sequence
# independent; do not pad, truncate, window, or mix samples.
def _sdpa_math_varlen(q, k, v, q_seqlen, kv_seqlen, *, chunk_queries=False, score_limit=2 * 1024**3):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    if len(q_seqlen) != len(kv_seqlen) or not q_seqlen:
        raise ValueError("SDPA Math requires matching nonempty sequence layouts")
    if sum(q_seqlen) != q.shape[0] or sum(kv_seqlen) != k.shape[0] or k.shape[0] != v.shape[0]:
        raise ValueError("SDPA Math sequence layout does not cover Q/K/V")
    # The score bound is not a total VRAM estimate. Keep the existing allocator
    # cap and device monitor active. LR retains the original unchunked path.
    # HR partitions queries only: each query attends to the entire original K/V.
    element_bytes = max(4, q.element_size(), k.element_size(), v.element_size())
    query_chunks = []
    for q_len, kv_len in zip(q_seqlen, kv_seqlen):
        if min(q_len, kv_len) <= 0:
            raise ValueError("SDPA Math diagnostic requires positive sequence lengths")
        row_bytes = q.shape[1] * kv_len * element_bytes
        if row_bytes > score_limit:
            raise RuntimeError("SDPA Math diagnostic one query row exceeds score guard")
        if not chunk_queries and row_bytes * q_len > score_limit:
            raise RuntimeError("SDPA Math diagnostic score matrix exceeds 2 GiB guard")
        query_chunks.append(min(q_len, score_limit // row_bytes) if chunk_queries else q_len)
    result = []
    q_start = kv_start = 0
    with sdpa_kernel(SDPBackend.MATH):
        for q_len, kv_len, chunk in zip(q_seqlen, kv_seqlen, query_chunks):
            k_part = k[kv_start:kv_start + kv_len].transpose(0, 1).unsqueeze(0)
            v_part = v[kv_start:kv_start + kv_len].transpose(0, 1).unsqueeze(0)
            for offset in range(0, q_len, chunk):
                q_part = q[q_start + offset:q_start + min(offset + chunk, q_len)].transpose(0, 1).unsqueeze(0)
                out = scaled_dot_product_attention(q_part, k_part, v_part, dropout_p=0.0, is_causal=False)
                result.append(out.squeeze(0).transpose(0, 1))
            q_start += q_len
            kv_start += kv_len
    return result[0] if len(result) == 1 else torch.cat(result, dim=0)


def _sdpa_efficient_varlen(q, k, v, q_seqlen, kv_seqlen):
    """Force fused efficient SDPA; no Math or Flash fallback."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    if len(q_seqlen) != len(kv_seqlen) or not q_seqlen:
        raise ValueError("Efficient SDPA requires matching nonempty sequence layouts")
    if sum(q_seqlen) != q.shape[0] or sum(kv_seqlen) != k.shape[0] or k.shape[0] != v.shape[0]:
        raise ValueError("Efficient SDPA sequence layout does not cover Q/K/V")
    result = []
    q_start = kv_start = 0
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        for q_len, kv_len in zip(q_seqlen, kv_seqlen):
            if min(q_len, kv_len) <= 0:
                raise ValueError("Efficient SDPA requires positive sequence lengths")
            query = q[q_start:q_start + q_len].transpose(0, 1).unsqueeze(0)
            key = k[kv_start:kv_start + kv_len].transpose(0, 1).unsqueeze(0)
            value = v[kv_start:kv_start + kv_len].transpose(0, 1).unsqueeze(0)
            # Fused kernels require last-dimension stride 1.
            query, key, value = (x if x.stride(-1) == 1 else x.contiguous()
                                 for x in (query, key, value))
            out = scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
            result.append(out.squeeze(0).transpose(0, 1))
            q_start += q_len
            kv_start += kv_len
    return result[0] if len(result) == 1 else torch.cat(result, dim=0)


def _sparse_sdpa_math(q, kv=None, v=None, *, chunk_queries=False, efficient_self=False, efficient_bf16=False):
    """Replacement for the full sparse-attention callable at its model call site.

    Accept the three positional forms used by SparseMultiHeadAttention:
    packed QKV, Q + packed KV, or separate Q/K/V. Preserve original sequence
    boundaries and the query tensor's layout, coordinates and caches.
    """
    import torch
    from trellis2.modules.sparse import VarLenTensor

    def flatten(tensor, packed=None):
        if isinstance(tensor, VarLenTensor):
            feats = tensor.feats
            lengths = []
            offset = 0
            for segment in tensor.layout:
                if segment.start != offset or segment.step not in (None, 1) or segment.stop <= offset:
                    raise ValueError("SDPA Math requires contiguous nonempty sequence layout")
                lengths.append(segment.stop - offset)
                offset = segment.stop
            if offset != feats.shape[0]:
                raise ValueError("SDPA Math sequence layout does not cover features")
        elif isinstance(tensor, torch.Tensor):
            if tensor.ndim != (5 if packed else 4):
                raise ValueError("Unexpected dense attention tensor rank")
            batch, length = tensor.shape[:2]
            feats = tensor.reshape(batch * length, *tensor.shape[2:])
            lengths = [length] * batch
        else:
            raise TypeError("Unsupported attention tensor")
        if feats.ndim != (4 if packed else 3) or (packed and feats.shape[1] != packed):
            raise ValueError("Unexpected packed attention feature shape")
        return feats, lengths

    query = q
    is_self = kv is None
    if kv is None:
        if v is not None or not isinstance(q, VarLenTensor):
            raise ValueError("Expected variable-length packed QKV")
        qkv, q_lengths = flatten(q, 3)
        q, k, v = qkv.unbind(dim=1)
        kv_lengths = q_lengths
    else:
        q, q_lengths = flatten(q)
        if v is None:
            packed_kv, kv_lengths = flatten(kv, 2)
            k, v = packed_kv.unbind(dim=1)
        else:
            k, kv_lengths = flatten(kv)
            v, v_lengths = flatten(v)
            if kv_lengths != v_lengths:
                raise ValueError("SDPA Math K/V sequence lengths differ")

    if efficient_bf16:
        # Match the requested BF16 inputs explicitly, including cross-attention
        # conditioning projections, and preserve the original query output dtype.
        result = _sdpa_efficient_varlen(
            q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
            q_lengths, kv_lengths).to(q.dtype)
    elif efficient_self and is_self:
        result = _sdpa_efficient_varlen(q, k, v, q_lengths, kv_lengths)
    else:
        result = _sdpa_math_varlen(q, k, v, q_lengths, kv_lengths, chunk_queries=chunk_queries)
    if isinstance(query, VarLenTensor):
        return query.replace(result)
    return result.reshape(*query.shape[:2], *result.shape[1:])


@contextmanager
def reuse_conditioning_residency(pipeline, pipeline_type):
    """Avoid one redundant model round trip between the two adjacent encodes."""
    if (os.getenv("SPATIALA_REUSE_COND_RESIDENCY", "0") != "1"
            or pipeline_type != "1536_cascade" or not pipeline.low_vram):
        yield
        return
    original = pipeline.get_cond
    model = pipeline.image_cond_model
    resident = False
    calls = 0

    def get_cond(image, resolution, *args, **kwargs):
        nonlocal resident, calls
        expected = (512, 1024)
        if calls >= len(expected) or resolution != expected[calls]:
            raise RuntimeError("Unexpected conditioning order; refusing residency optimization")
        if not resident:
            # Mark before transfer so recovery also covers a partially moved model.
            resident = True
            model.to(pipeline.device)
        previous = pipeline.low_vram
        pipeline.low_vram = False  # Only suppress the original get_cond's transfers.
        try:
            result = original(image, resolution, *args, **kwargs)
        finally:
            pipeline.low_vram = previous
        calls += 1
        if calls == 2:
            model.cpu()
            resident = False
            log.info("1536 cascade: reused conditioning residency for 512/1024; model offloaded")
        return result

    try:
        with patch.object(pipeline, "get_cond", get_cond):
            yield
    finally:
        if resident:
            model.cpu()


@contextmanager
def low_resolution_shape_attention(pipeline, pipeline_type):
    """Independent opt-in LR/HR SDPA diagnostics for 1536 cascade shape samplers."""
    from functools import partial

    lr_setting = os.getenv("SPATIALA_1536_LR_SDPA_MATH", "0")
    lr_efficient = os.getenv("SPATIALA_1536_LR_SDPA_EFFICIENT_BF16", "0")
    hr_setting = os.getenv("SPATIALA_1536_HR_SDPA_MATH", "0")
    hybrid_setting = os.getenv("SPATIALA_1536_HR_SDPA_HYBRID", "0")
    if any(setting not in ("0", "1") for setting in (lr_setting, lr_efficient, hr_setting, hybrid_setting)):
        raise ValueError("1536 SDPA flags must be 0 or 1")
    if lr_setting == "1" and lr_efficient == "1":
        raise ValueError("LR SDPA Math and efficient BF16 modes are mutually exclusive")
    if hr_setting == "1" and hybrid_setting == "1":
        raise ValueError("HR SDPA Math and hybrid modes are mutually exclusive")
    if pipeline_type != "1536_cascade" or (lr_setting == lr_efficient == hr_setting == hybrid_setting == "0"):
        yield
        return
    sampler = pipeline.shape_slat_sampler
    low_model = pipeline.models["shape_slat_flow_model_512"] if "1" in (lr_setting, lr_efficient) else None
    high_model = pipeline.models["shape_slat_flow_model_1024"] if "1" in (hr_setting, hybrid_setting) else None
    original = sampler.sample

    def sample(model, *args, **kwargs):
        if low_model is not None and model is low_model:
            stage = "512"
            math_attention = (partial(_sparse_sdpa_math, efficient_bf16=True)
                              if lr_efficient == "1" else _sparse_sdpa_math)
        elif high_model is not None and model is high_model:
            stage = "1024"
            if hybrid_setting == "1":
                math_attention = partial(_sparse_sdpa_math, chunk_queries=True, efficient_self=True)
            else:
                math_attention = partial(_sparse_sdpa_math, chunk_queries=True)
        else:
            return original(model, *args, **kwargs)
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from trellis2.modules.attention import config as attention
        from trellis2.modules.sparse import config as sparse_config
        from trellis2.modules.sparse.attention import modules as sparse_attention_modules

        previous = attention.BACKEND, sparse_config.ATTN
        if previous != ("flash_attn", "flash_attn"):
            raise RuntimeError("Shape SDPA Math requires original dense/sparse FlashAttention settings")
        if stage == "512":
            if lr_efficient == "1":
                log.info("1536 cascade: efficient BF16 SDPA enabled for 512 shape flow self/cross attention (full K/V; no fallback)")
            else:
                log.info("1536 cascade: SDPA Math enabled only for 512 shape flow sampler")
        elif hybrid_setting == "1":
            log.info("1536 cascade: HR hybrid SDPA enabled (efficient self-attention; bounded Math cross-attention; no fused fallback)")
        else:
            log.info("1536 cascade: query-chunked SDPA Math enabled for 1024 shape flow sampler (2 GiB score bound; full K/V)")
        attention.BACKEND = "sdpa"
        backend = (SDPBackend.EFFICIENT_ATTENTION if stage == "512" and lr_efficient == "1"
                   else SDPBackend.MATH)
        try:
            # Patch the exact global callable resolved by SparseMultiHeadAttention.forward.
            # Do not modify upstream files or intercept its internal imports.
            with patch.object(sparse_attention_modules, "sparse_scaled_dot_product_attention", math_attention), \
                    sdpa_kernel(backend):
                return original(model, *args, **kwargs)
        finally:
            attention.BACKEND, sparse_config.ATTN = previous
            log.info("1536 cascade: %s shape sampler finished; dense/sparse FlashAttention restored", stage)

    with patch.object(sampler, "sample", sample):
        yield


class Trellis2Engine:
    """Load the upstream model and serialize inference on one CUDA worker."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or os.environ.get("TRELLIS2_MODEL_ID", DEFAULT_MODEL_ID)
        self.status = "loading"
        self.stage = "initializing"
        self.error: str | None = None
        self.gpu_name: str | None = None
        self.vram_gb: float | None = None
        self.low_vram: bool | None = None
        self.load_time_s: float | None = None
        self.weight_load_threads = None
        self.weight_load_time_s = None
        self._pipeline: Any = None
        self._torch: Any = None
        self._o_voxel: Any = None
        self._gpu_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._load_thread: threading.Thread | None = None

    def start_loading(self) -> None:
        with self._state_lock:
            if self._pipeline is not None or (self._load_thread is not None and self._load_thread.is_alive()):
                return
            self._load_thread = threading.Thread(target=self._load_worker, name="trellis2-loader", daemon=True)
            self._load_thread.start()

    def _load_worker(self) -> None:
        started = time.monotonic()
        try:
            import torch
            import o_voxel
            from trellis2.pipelines import Trellis2ImageTo3DPipeline

            self._torch = torch
            self._o_voxel = o_voxel
            if __package__:
                from .gpu_policy import validate_cuda
            else:
                from gpu_policy import validate_cuda
            validate_cuda(torch)  # Fail before downloading or moving any model weights.
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU is not available inside the container.")
            properties = torch.cuda.get_device_properties(0)
            self.gpu_name = properties.name
            self.vram_gb = round(properties.total_memory / 1024**3, 2)
            build = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
            log.info("Detected GPU: %s (%.2f GiB), server_build=%s, image_revision=%s",
                     self.gpu_name, self.vram_gb, build, os.environ.get("SPATIALA_REVISION", "unknown"))
            self.stage = "downloading_or_loading_weights"
            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            if token:
                os.environ.setdefault("HF_TOKEN", token)
            if __package__:
                from .global_weights import weight_load_threads
            else:
                from global_weights import weight_load_threads
            weights_started = time.monotonic()
            with weight_load_threads(torch) as thread_info:
                self.weight_load_threads = thread_info
                pipeline = Trellis2ImageTo3DPipeline.from_pretrained(self.model_id)
            self.weight_load_time_s = time.monotonic() - weights_started
            # FlexGEMM reads ctx.needs_input_grad even inside the pipeline's no_grad forward.
            pipeline.models["tex_slat_decoder"].requires_grad_(False)
            self.low_vram = pipeline.low_vram
            self.stage = "moving_to_cuda"
            pipeline.cuda()
            with self._state_lock:
                self._pipeline = pipeline
                self.status = "ready"
                self.stage = "ready"
                self.error = None
                self.load_time_s = round(time.monotonic() - started, 2)
            log.info("Upstream TRELLIS.2 ready in %.2fs (low_vram=%s)", self.load_time_s, self.low_vram)
        except Exception as exc:
            log.exception("Failed to load TRELLIS.2")
            with self._state_lock:
                self.status = "error"
                self.stage = "failed"
                self.error = f"{type(exc).__name__}: {exc}"

    def health_info(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "status": self.status, "stage": self.stage, "error": self.error,
                "model_id": self.model_id, "gpu": self.gpu_name, "vram_gb": self.vram_gb,
                "low_vram": self.low_vram, "load_time_s": self.load_time_s,
                "image_revision": os.environ.get("SPATIALA_REVISION", "unknown"),
            }

    def _release_vram(self, offload_models: bool = False) -> bool:
        recovered = True
        if offload_models and self.low_vram and self._pipeline is not None:
            models = list(getattr(self._pipeline, "models", {}).values())
            for name in ("image_cond_model", "rembg_model"):
                model = getattr(self._pipeline, name, None)
                if model is not None:
                    models.append(model)
            for model in models:
                try:
                    model.cpu()
                except Exception:
                    recovered = False
                    log.exception("Could not offload %s during recovery", type(model).__name__)
            decoder = getattr(self._pipeline, "models", {}).get("shape_slat_decoder")
            if decoder is not None and hasattr(decoder, "low_vram"):
                decoder.low_vram = False  # Upstream resets this only on normal return.
        gc.collect()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
        return recovered

    def validate_pipeline_gpu(self, pipeline_type: str, texture_size: int = 2048) -> None:
        if self.vram_gb is None:
            return
        if __package__:
            from .gpu_policy import validate_device
        else:
            from gpu_policy import validate_device
        validate_device(self.gpu_name, int(self.vram_gb * 1024**3), pipeline_type=pipeline_type,
                        texture_size=texture_size)

    def _run_once(
        self, image: Image.Image, params: GenerationParams, out_path: Path,
        pipeline_type: str, on_stage: Callable[[str], None] | None = None, probe=None,
        on_metadata=None,
    ) -> Path:
        def emit(stage: str) -> None:
            if on_stage is not None:
                on_stage(stage)

        def call(stage, fn, *args, **kwargs):
            if probe is None:
                return fn(*args, **kwargs)
            return probe.call(stage, fn, *args, **kwargs)

        mesh = glb = None
        temporary = out_path.with_name(f".export-{uuid.uuid4().hex}.glb")
        try:
            emit("diffusion_inference")
            log.info("TRELLIS.2 inference pipeline=%s seed=%d", pipeline_type, params.seed)
            # Keep upstream's adaptive token budget; log the actual decoded grid below.
            mesh = call("pipeline.run", self._pipeline.run,
                image, seed=params.seed, preprocess_image=params.preprocess_image,
                pipeline_type=pipeline_type,
            )[0]
            log.info("Decoded resolution %d, vertices=%d faces=%d material_voxels=%d",
                     round(1 / mesh.voxel_size), len(mesh.vertices), len(mesh.faces), len(mesh.coords))
            if on_metadata is not None:
                on_metadata({'decoded_resolution': round(1 / mesh.voxel_size)})
            emit("simplifying_mesh")
            # Microsoft example.py applies this face limit before GLB export.
            call("simplifying_mesh", mesh.simplify, 16_777_216)
            emit("baking_textures")
            # Explicit validation-only switch to the exact unpatched upstream
            # exporter. Both paths use the same original geometry operators.
            vanilla_export = os.getenv("SPATIALA_VANILLA_EXPORT", "0") == "1"
            exporter = self._o_voxel.postprocess.to_glb
            if vanilla_export:
                from o_voxel.postprocess_upstream import to_glb as exporter
            log.info("Export material path: %s", "vanilla upstream" if vanilla_export else "material recovery")
            glb = call("9.to_glb", exporter,
                vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
                coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=params.decimation_target, texture_size=params.texture_size,
                remesh=params.remesh, remesh_band=params.remesh_band,
                remesh_project=params.remesh_project, verbose=True,
                **({"check_material_support": True} if pipeline_type == "1536_cascade" and not vanilla_export else {}),
            )
            emit("exporting_glb")
            call("exporting_glb", glb.export, str(temporary), extension_webp=params.extension_webp)
            _atomic_replace(temporary, out_path)
            return out_path
        finally:
            temporary.unlink(missing_ok=True)
            del mesh, glb

    def generate_glb(
        self, image: Image.Image, params: GenerationParams, out_path: Path,
        on_stage: Callable[[str], None] | None = None,
        profile_dir: Path | None = None, on_metadata=None,
        *, use_sparse_sdpa: bool = True,
    ) -> Path:
        stage = "initializing"
        def update(name):
            nonlocal stage
            stage = name
            if on_stage is not None:
                on_stage(name)

        with self._gpu_lock:
            if self.status != "ready" or self._pipeline is None:
                raise RuntimeError(f"Model is not ready (status={self.status}, error={self.error})")
            self.validate_pipeline_gpu(params.pipeline_type, params.texture_size)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            session = nullcontext(None)
            if os.environ.get("SPATIALA_MEM_PROFILE") == "1":
                if __package__:
                    from .memory_probe import profile_job
                else:  # Docker runs uvicorn server:app in /app
                    from memory_probe import profile_job
                # Sync /generate deletes its temporary GLB directory at request exit.
                parent = profile_dir or out_path.parent
                if profile_dir is None and not _JOB_ID_RE.fullmatch(parent.name):
                    parent = _default_jobs_dir() / "profiles"
                session = profile_job(self, parent, params, _is_oom_like, honor_env=profile_dir is None)
            with session as probe:
                try:
                    with sparse_structure_attention(self._pipeline, params.pipeline_type, enabled=use_sparse_sdpa), \
                            low_resolution_shape_attention(self._pipeline, params.pipeline_type), \
                            reuse_conditioning_residency(self._pipeline, params.pipeline_type):
                        output = self._run_once(image, params, out_path, params.pipeline_type, update, probe,
                                                **({'on_metadata': on_metadata} if on_metadata else {}))
                    self._release_vram()
                    return output
                except Exception as exc:
                    oom = _is_oom_like(exc)
                    _clear_oom_traceback_frames(exc)
                    try:
                        recovered = self._release_vram(offload_models=True)
                    except Exception:
                        recovered = False
                        log.exception("Memory cleanup failed")
                    if not recovered:
                        with self._state_lock:
                            self.status, self.stage = "error", "recovery_failed"
                            self.error = "GPU memory cleanup failed. Restart this worker."
                    if oom:
                        where = probe.failure if probe else None
                        if not where and stage == "diffusion_inference":
                            where = _pipeline_oom_stage(exc)
                        raise GenerationMemoryError(
                            f"Memory exhausted during {where or stage}: {exc}. "
                            "Inspect worker GPU usage and the SPATIALA_MEM_PROFILE trace."
                        ) from exc
                    raise


@dataclass
class JobRecord:
    job_id: str
    status: str  # queued | loading_weights | running | completed | failed
    stage: str
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    stage_started_at: float | None = None
    effective_pipeline_type: str | None = None
    glb_path: Path | None = None
    error: str | None = None
    request_fingerprint: str | None = None

    def elapsed_s(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        start = self.started_at if self.started_at is not None else self.created_at
        return round(max(0.0, end - start), 2)

    def stage_elapsed_s(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        start = (
            self.stage_started_at
            if self.stage_started_at is not None
            else (self.started_at if self.started_at is not None else self.created_at)
        )
        return round(max(0.0, end - start), 2)

    def total_elapsed_s(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        return round(max(0.0, end - self.created_at), 2)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "elapsed_s": self.elapsed_s(),
            "stage_elapsed_s": self.stage_elapsed_s(),
            "total_elapsed_s": self.total_elapsed_s(),
            "effective_pipeline_type": self.effective_pipeline_type,
            "error": self.error,
            "download_url": f"/jobs/{self.job_id}/glb" if self.status == "completed" else None,
        }
        return payload


def _atomic_replace(src: Path, dst: Path, retries: int = 8) -> None:
    """Replace dst with src, retrying brief Windows/NFS sharing violations."""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.01 * (attempt + 1))


class JobManager:
    """Single-worker async job queue with disk-backed status and bounded GLB retention."""

    def __init__(
        self,
        engine: InferenceEngine,
        jobs_dir: Path,
        max_retained_jobs: int = MAX_RETAINED_JOBS,
    ) -> None:
        self._engine = engine
        self._jobs_dir = jobs_dir
        self._max_retained_jobs = max(1, max_retained_jobs)
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trellis2-job")
        try:
            self._supports_on_stage = "on_stage" in inspect.signature(engine.generate_glb).parameters
        except (ValueError, TypeError):
            self._supports_on_stage = False

    def _write_status(self, record: JobRecord) -> None:
        job_dir = self._jobs_dir / record.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "job_id": record.job_id,
            "status": record.status,
            "stage": record.stage,
            "created_at": record.created_at,
            "started_at": record.started_at,
            "finished_at": record.finished_at,
            "stage_started_at": record.stage_started_at,
            "effective_pipeline_type": record.effective_pipeline_type,
            "error": record.error,
            "request_fingerprint": record.request_fingerprint,
        }
        tmp_path = job_dir / f"status.{uuid.uuid4().hex[:6]}.tmp"
        try:
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            _atomic_replace(tmp_path, job_dir / "status.json")
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _read_status(self, job_id: str) -> JobRecord | None:
        if not _JOB_ID_RE.match(job_id):
            return None
        if not self._jobs_dir.is_dir():
            return None
        try:
            job_dir = self._jobs_dir / job_id
            status_file = job_dir / "status.json"
            if not status_file.is_file():
                return None
            data = json.loads(status_file.read_text(encoding="utf-8"))
            return JobRecord(
                job_id=data["job_id"],
                status=data["status"],
                stage=data["stage"],
                created_at=float(data["created_at"]),
                started_at=float(data["started_at"]) if data.get("started_at") is not None else None,
                finished_at=float(data["finished_at"]) if data.get("finished_at") is not None else None,
                stage_started_at=(
                    float(data["stage_started_at"]) if data.get("stage_started_at") is not None else None
                ),
                effective_pipeline_type=data.get("effective_pipeline_type"),
                glb_path=job_dir / "mesh.glb",
                error=data.get("error"),
                request_fingerprint=data.get("request_fingerprint"),
            )
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            log.warning("Failed to read job status for %s: %s", job_id, exc)
            return None

    def submit(
        self, image: Image.Image, params: GenerationParams,
        request_key: str | None = None, fingerprint: str | None = None,
    ) -> JobRecord:
        job_id = hashlib.sha256(request_key.encode()).hexdigest()[:12] if request_key else uuid.uuid4().hex[:12]
        job_dir = self._jobs_dir / job_id
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        try:
            job_dir.mkdir()
        except FileExistsError:
            record = self.get(job_id)
            if record is None:
                raise HTTPException(status_code=503, detail="An identical submission is being registered. Retry shortly.")
            if record.request_fingerprint != fingerprint:
                raise HTTPException(status_code=409, detail="This idempotency key belongs to a different submission.")
            return record
        out_path = job_dir / "mesh.glb"
        now = time.time()

        if self._engine.status == "loading":
            initial_status = "loading_weights"
            initial_stage = self._engine.stage or "loading_weights"
        else:
            initial_status = "queued"
            initial_stage = "queued"

        record = JobRecord(
            job_id=job_id,
            status=initial_status,
            stage=initial_stage,
            created_at=now,
            stage_started_at=now,
            effective_pipeline_type=params.pipeline_type,
            glb_path=out_path,
            request_fingerprint=fingerprint,
        )
        with self._lock:
            try:
                self._write_status(record)
            except OSError:
                job_dir.rmdir()
                raise
            self._jobs[job_id] = record
            self._prune_locked()

        self._executor.submit(self._run_job, job_id, image, params, out_path)
        return record

    def _run_job(
        self, job_id: str, image: Image.Image, params: GenerationParams, out_path: Path
    ) -> None:
        last_stage: str | None = None
        while self._engine.status == "loading":
            if self._stop_event.is_set():
                return
            current_stage = self._engine.stage or "loading_weights"
            if current_stage != last_stage:
                with self._lock:
                    record = self._jobs.get(job_id)
                    if record is None:
                        return
                    record.status = "loading_weights"
                    record.stage = current_stage
                    record.stage_started_at = time.time()
                    self._write_status(record)
                last_stage = current_stage
            self._stop_event.wait(0.05)

        if self._engine.status == "error":
            now = time.time()
            with self._lock:
                record = self._jobs.get(job_id)
                if record is None:
                    return
                record.status = "failed"
                record.stage = "failed"
                record.stage_started_at = now
                record.error = f"TRELLIS.2 failed to initialize: {self._engine.error}"
                record.finished_at = now
                self._write_status(record)
            return

        now = time.time()
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            record.status = "running"
            record.stage = "generating"
            record.started_at = now
            record.stage_started_at = now
            self._write_status(record)

        def _update_stage(stage_name: str) -> None:
            with self._lock:
                rec = self._jobs.get(job_id)
                if rec is None:
                    return
                rec.stage = stage_name
                rec.stage_started_at = time.time()
                self._write_status(rec)

        # Must end in .glb because trimesh.export() infers format from the file extension
        tmp_glb = out_path.parent / ".mesh.tmp.glb"
        try:
            log.info("Starting GPU job %s", job_id)
            if self._supports_on_stage:
                self._engine.generate_glb(image, params, tmp_glb, on_stage=_update_stage)
            else:
                self._engine.generate_glb(image, params, tmp_glb)
            _atomic_replace(tmp_glb, out_path)
            done_ts = time.time()
            with self._lock:
                record.status = "completed"
                record.stage = "completed"
                record.stage_started_at = done_ts
                record.finished_at = done_ts
                self._write_status(record)
        except Exception as exc:
            tmp_glb.unlink(missing_ok=True)
            log.exception("Job %s failed", job_id)
            fail_ts = time.time()
            with self._lock:
                failed_stage = record.stage
                record.status = "failed"
                record.stage = "failed"
                record.stage_started_at = fail_ts
                if isinstance(exc, GenerationMemoryError):
                    record.error = str(exc)  # The engine has already identified the failing stage.
                else:
                    record.error = f"{failed_stage}: {type(exc).__name__}: {exc}"
                    if _is_oom_like(exc):
                        record.error += " (memory exhausted at the requested settings; check GPU and host memory)"
                record.finished_at = fail_ts
                self._write_status(record)

    def queue_position(self, job_id: str) -> int:
        """Return 1-based queue position for queued/loading jobs, or 0 otherwise."""
        with self._lock:
            pending = sorted(
                (r for r in self._jobs.values() if r.status in {"queued", "loading_weights"}),
                key=lambda r: r.created_at,
            )
            for idx, rec in enumerate(pending, start=1):
                if rec.job_id == job_id:
                    return idx
        return 0

    def stats(self) -> dict[str, Any]:
        """Return current active job and queue depth."""
        with self._lock:
            active_id = next((r.job_id for r in self._jobs.values() if r.status == "running"), None)
            queued = sum(1 for r in self._jobs.values() if r.status in {"queued", "loading_weights"})
        return {"active_job_id": active_id, "queued_jobs": queued}

    def get(self, job_id: str) -> JobRecord | None:
        if not _JOB_ID_RE.match(job_id):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None:
                return record
        return self._read_status(job_id)

    def _prune_locked(self) -> None:
        if not self._jobs_dir.is_dir():
            return
        entries: list[tuple[float, str, Path, str | None]] = []
        for child in self._jobs_dir.iterdir():
            if not child.is_dir() or not _JOB_ID_RE.match(child.name):
                continue
            rec = self._jobs.get(child.name) or self._read_status(child.name)
            status_val = rec.status if rec is not None else None
            created = rec.created_at if rec is not None else child.stat().st_mtime
            if rec is None and time.time() - created < 60:
                continue
            entries.append((created, child.name, child, status_val))

        if len(entries) <= self._max_retained_jobs:
            return
        entries.sort(key=lambda item: item[0])
        excess = len(entries) - self._max_retained_jobs
        for _, jid, jdir, status_val in entries:
            if excess <= 0:
                break
            if status_val in {"queued", "loading_weights", "running"}:
                continue
            self._jobs.pop(jid, None)
            shutil.rmtree(jdir, ignore_errors=True)
            excess -= 1

    def shutdown(self) -> None:
        self._stop_event.set()
        self._executor.shutdown(wait=True, cancel_futures=True)


def _default_jobs_dir() -> Path:
    env_dir = os.environ.get("TRELLIS2_JOBS_DIR")
    if env_dir:
        return Path(env_dir)
    for root in (Path("/runpod-volume"), Path("/workspace")):
        if root.is_dir() and os.access(root, os.W_OK):
            return root / "jobs"
    return Path(tempfile.gettempdir()) / "trellis2_jobs"


def _decode_uploaded_image(raw: bytes) -> Image.Image:
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded image is empty.")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            has_alpha = img.mode in ("RGBA", "LA") or ("transparency" in img.info)
            converted = img.convert("RGBA" if has_alpha else "RGB")
            return converted
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image upload: {exc}",
        ) from exc


def _require_ready_engine(engine: InferenceEngine) -> None:
    if engine.status == "ready":
        return
    if engine.status == "error":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"TRELLIS.2 failed to initialize: {engine.error}",
        )
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=f"TRELLIS.2 is still loading ({engine.stage}). Retry once /health is ready.",
    )


def create_app(
    engine: InferenceEngine | None = None,
    jobs_dir: Path | None = None,
    api_key: str | None = None,
    autoload: bool | None = None,
) -> FastAPI:
    """Create the FastAPI application with optional dependency overrides for testing."""
    resolved_engine = engine if engine is not None else Trellis2Engine()
    resolved_jobs_dir = jobs_dir if jobs_dir is not None else _default_jobs_dir()
    resolved_api_key = os.environ.get("API_KEY", "") if api_key is None else api_key
    should_autoload = (
        os.environ.get("TRELLIS2_SKIP_AUTOLOAD", "0") != "1" if autoload is None else autoload
    )

    manager = JobManager(resolved_engine, resolved_jobs_dir)

    def check_job_gpu(params: GenerationParams) -> None:
        if isinstance(resolved_engine, Trellis2Engine):
            try:
                resolved_engine.validate_pipeline_gpu(params.pipeline_type, params.texture_size)
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    def verify_api_key(
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> None:
        if not resolved_api_key:
            return
        candidate = x_api_key or ""
        if not candidate and authorization and authorization.lower().startswith("bearer "):
            candidate = authorization[7:].strip()
        if not candidate or not secrets.compare_digest(candidate, resolved_api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid API key.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        resolved_jobs_dir.mkdir(parents=True, exist_ok=True)
        if should_autoload:
            resolved_engine.start_loading()
        try:
            yield
        finally:
            manager.shutdown()

    fastapi_app = FastAPI(
        title="TRELLIS.2 RunPod Inference Server",
        version="1.0.0",
        lifespan=lifespan,
    )

    @fastapi_app.get("/ping")
    def ping() -> Response:
        if resolved_engine.status in {"ready", "loading"}:
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={"status": "healthy", "model_status": resolved_engine.status},
            )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"status": "error", "error": resolved_engine.error},
        )

    @fastapi_app.get("/health")
    def health() -> dict[str, Any]:
        info = resolved_engine.health_info()
        info.update(manager.stats())
        return info

    @fastapi_app.post("/jobs", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(verify_api_key)])
    async def create_job(
        image: UploadFile = File(...),
        params: GenerationParams = Depends(parse_generation_params),
        idempotency_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if resolved_engine.status == "error":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"TRELLIS.2 failed to initialize: {resolved_engine.error}",
            )
        check_job_gpu(params)
        if idempotency_key is not None and not _IDEMPOTENCY_KEY_RE.fullmatch(idempotency_key):
            raise HTTPException(status_code=422, detail="Idempotency-Key must contain 32 lowercase hexadecimal digits.")
        raw = await image.read()
        fingerprint = None
        if idempotency_key is not None:
            digest = hashlib.sha256(params.model_dump_json().encode())
            digest.update(b"\0")
            digest.update(raw)
            fingerprint = digest.hexdigest()
        record = manager.submit(_decode_uploaded_image(raw), params, idempotency_key, fingerprint)
        return {
            "job_id": record.job_id,
            "status": record.status,
            "stage": record.stage,
            "model_status": resolved_engine.status,
            "status_url": f"/jobs/{record.job_id}",
            "download_url": f"/jobs/{record.job_id}/glb",
        }

    @fastapi_app.get("/jobs/{job_id}", dependencies=[Depends(verify_api_key)])
    def get_job(job_id: str) -> dict[str, Any]:
        record = manager.get(job_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown job: {job_id}")
        payload = record.to_dict()
        payload["queue_position"] = manager.queue_position(job_id)
        payload["model_status"] = resolved_engine.status
        payload["model_stage"] = resolved_engine.stage
        if payload.get("status") == "loading_weights":
            payload["stage"] = resolved_engine.stage or payload.get("stage")
        return payload

    @fastapi_app.get("/jobs/{job_id}/glb", dependencies=[Depends(verify_api_key)])
    def download_job_glb(job_id: str) -> FileResponse:
        record = manager.get(job_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown job: {job_id}")
        if record.status != "completed" or record.glb_path is None or not record.glb_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Job {job_id} is not completed (status={record.status}, error={record.error}).",
            )
        return FileResponse(
            path=record.glb_path,
            media_type="model/gltf-binary",
            filename=f"{job_id}.glb",
        )

    @fastapi_app.post("/generate", dependencies=[Depends(verify_api_key)])
    async def generate_sync(
        image: UploadFile = File(...),
        params: GenerationParams = Depends(parse_generation_params),
    ) -> Response:
        _require_ready_engine(resolved_engine)
        check_job_gpu(params)
        pil_image = _decode_uploaded_image(await image.read())
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "mesh.glb"
            try:
                resolved_engine.generate_glb(pil_image, params, out_path)
            except GenerationMemoryError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            payload = out_path.read_bytes()
        return Response(
            content=payload,
            media_type="model/gltf-binary",
            headers={"Content-Disposition": 'attachment; filename="mesh.glb"'},
        )

    return fastapi_app


app = create_app(autoload=False)  # Queue imports must never initiate a second model load.
