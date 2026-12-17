"""Synchronous RunPod queue handler. No HTTP serving or artifact download in the GPU lifecycle."""
import json
from contextlib import nullcontext, contextmanager, ExitStack
import os
from pathlib import Path
import threading
import time

if __package__:
    from .texture_replay_capture import texture_replay_capture
    from .texture_noise_probe import texture_noise_probe
    from .material_trace import material_trace
    from .stage_geometry import stage_geometry
    from .device_memory import DeviceMemory
    from .gpu_policy import validate_cuda
    from .artifact_store import ArtifactStore, publish_json
    from .server import GenerationParams, Trellis2Engine, _decode_uploaded_image
    from pipeline.job_protocol import SCHEMA_VERSION, fingerprint, identifier, sha256_file
else:
    from texture_replay_capture import texture_replay_capture
    from texture_noise_probe import texture_noise_probe
    from material_trace import material_trace
    from stage_geometry import stage_geometry
    from device_memory import DeviceMemory
    from gpu_policy import validate_cuda
    from artifact_store import ArtifactStore, publish_json
    from server import GenerationParams, Trellis2Engine, _decode_uploaded_image
    from job_protocol import SCHEMA_VERSION, fingerprint, identifier, sha256_file


class PerformanceTiming:
    """Opt-in wall-clock observations; no CUDA synchronization, tensor copies or RNG calls."""

    def __init__(self):
        self.started = time.monotonic()
        self.marks = []
        self.calls = {}
        self.sources = {}
        self.warnings = []
        self.owner = threading.get_ident()
        self.enabled = os.getenv("SPATIALA_PERF_TIMING") == "1"

    def mark(self, name):
        if self.enabled:
            self.marks.append({"stage": name, "seconds_since_handler_entry": time.monotonic() - self.started})

    @contextmanager
    def span(self, name):
        if not self.enabled:
            yield
            return
        started = time.monotonic()
        try:
            yield
        finally:
            elapsed = time.monotonic() - started
            row = self.calls.setdefault(name, {"calls": 0, "seconds": 0.0, "max_seconds": 0.0})
            row["calls"] += 1
            row["seconds"] += elapsed
            row["max_seconds"] = max(row["max_seconds"], elapsed)

    @contextmanager
    def observe_export(self):
        if not self.enabled:
            yield
            return
        from functools import wraps
        from unittest.mock import patch
        import inspect
        with ExitStack() as cleanup:
            try:
                from cumesh import CuMesh
                from cumesh.xatlas import Atlas
                for cls, names in (
                    (CuMesh, ("uv_unwrap", "compute_charts", "read_atlas_charts",
                              "read", "remove_degenerate_faces", "simplify",
                              "fill_holes", "compute_vertex_normals")),
                    (Atlas, ("add_mesh", "compute_charts", "pack_charts", "get_mesh")),
                ):
                    source = inspect.getsourcefile(cls)
                    if source:
                        self.sources[cls.__name__] = sha256_file(source)
                    for name in names:
                        original = getattr(cls, name, None)
                        if not callable(original):
                            self.warnings.append(cls.__name__ + "." + name + " unavailable")
                            continue
                        label = cls.__name__ + "." + name
                        def wrap(fn, key):
                            @wraps(fn)
                            def observed(*args, **kwargs):
                                if threading.get_ident() != self.owner:
                                    return fn(*args, **kwargs)
                                with self.span(key):
                                    return fn(*args, **kwargs)
                            return observed
                        cleanup.enter_context(patch.object(cls, name, wrap(original, label)))
            except Exception as error:
                self.warnings.append("Export instrumentation incomplete: " + type(error).__name__)
            yield

    @contextmanager
    def observe_pipeline(self, engine):
        """Measure stage wall times without synchronizing CUDA or changing tensors."""
        pipeline = getattr(engine, "_pipeline", None)
        if not self.enabled or pipeline is None:
            yield
            return
        from functools import wraps
        from unittest.mock import patch
        with ExitStack() as cleanup:
            for name in ("preprocess_image", "get_cond", "sample_sparse_structure",
                         "sample_shape_slat", "sample_shape_slat_cascade",
                         "sample_tex_slat", "decode_shape_slat", "decode_tex_slat",
                         "decode_latent"):
                original = getattr(pipeline, name, None)
                if not callable(original):
                    self.warnings.append("pipeline." + name + " unavailable")
                    continue
                def wrap(fn, key):
                    @wraps(fn)
                    def observed(*args, **kwargs):
                        with self.span(key):
                            return fn(*args, **kwargs)
                    return observed
                cleanup.enter_context(patch.object(pipeline, name, wrap(original, "pipeline." + name)))
            yield

    def save(self, directory, engine):
        if not self.enabled:
            return
        self.mark("timing_report")
        keys = ("SPATIALA_MEM_PROFILE", "SPATIALA_GEOMETRY_TRACE", "SPATIALA_GEOMETRY_DEPTH",
                "SPATIALA_DUAL_GRID_ROI", "SPATIALA_MEMORY_ONLY", "SPATIALA_RELEASE_UPSAMPLE_CACHE",
                "SPATIALA_VANILLA_EXPORT", "SPATIALA_GPU_TIER", "SPATIALA_REVISION",
                "ATTN_BACKEND", "SPARSE_ATTN_BACKEND", "SPARSE_CONV_BACKEND",
                "SPATIALA_1536_SPARSE_SDPA", "SPATIALA_1536_LR_SDPA_MATH", "SPATIALA_1536_HR_SDPA_MATH", "SPATIALA_1536_HR_SDPA_HYBRID", "SPATIALA_1536_LR_SDPA_EFFICIENT_BF16", "SPATIALA_REUSE_COND_RESIDENCY",
                "SPATIALA_PACKED_COORD_UNIQUE", "SPATIALA_FINAL_ONLY_SAMPLING", "SPATIALA_STAGE_GEOMETRY", "SPATIALA_MATERIAL_TRACE", "SPATIALA_TEXTURE_NOISE_SEED", "SPATIALA_TEXTURE_ATTN_MODE", "SPATIALA_TEXTURE_REPLAY_CAPTURE", "SPATIALA_TEXTURE_REPLAY_ROI", "SPATIALA_TEXTURE_DECODER_PRECISION", "SPATIALA_GLOBAL_HYDRATE_WORKERS", "SPATIALA_WEIGHT_LOAD_THREADS")
        publish_json(directory / "performance-timing.json", {
            "marks": self.marks, "calls": self.calls, "sources": self.sources,
            "warnings": self.warnings, "gpu": getattr(engine, "gpu_name", None),
            "model_load_time_s": getattr(engine, "load_time_s", None),
            "weight_load_time_s": getattr(engine, "weight_load_time_s", None),
            "weight_load_threads": getattr(engine, "weight_load_threads", None),
            "environment": {k: os.getenv(k) for k in keys},
            "limitations": "Inclusive host wall times; nested calls overlap. Async CUDA work can be charged to later calls. No added CUDA synchronization. Model load time may belong to an earlier warm-worker job."
        })


class QueueWorker:
    def __init__(self, store=None, engine=None):
        self.store = store
        self.engine = engine
        self.lock = threading.Lock()

    def __call__(self, event):
        timing = PerformanceTiming()
        body = event.get('input')
        if isinstance(body,dict) and 'diagnostic' in body:
            if __package__:
                from .decoder_diagnostic_job import run
            else:
                from decoder_diagnostic_job import run
            return run(self,event,body)
        if not isinstance(body, dict) or set(body) != {'schema_version', 'client_job_id', 'input_sha256', 'params'}:
            raise ValueError('Queue input requires schema_version, client_job_id, input_sha256 and params only')
        if type(body['schema_version']) is not int or body['schema_version'] != SCHEMA_VERSION:
            raise ValueError('Unsupported queue schema version')
        job_id = identifier(body['client_job_id'])
        params = GenerationParams.model_validate(body['params'])
        fp = fingerprint(body['input_sha256'], params.model_dump())
        with self.lock:
            store = self.store or ArtifactStore(quota_bytes=int(os.environ['SPATIALA_VOLUME_QUOTA_BYTES']))
            existing = store.completion(job_id, fp)
            if existing is not None:
                return existing
            with timing.span('storage_headroom'):
                store.headroom()
            timing.mark('before_claim')
            with store.claim(job_id, fp, event.get('id')) as (attempt, directory):
                timing.mark('claimed')
                job = store.job(job_id)
                monitor = None
                def progress(stage):
                    timing.mark(stage)
                    if monitor is not None:
                        monitor.mark(stage)
                    publish_json(job / 'status.json', {'schema_version': SCHEMA_VERSION,
                        'job_id': job_id, 'attempt_id': attempt, 'request_fingerprint': fp,
                        'status': 'IN_PROGRESS', 'stage': stage, 'time': time.time()})
                started = time.monotonic()
                try:
                    qualified = {v.strip() for v in os.getenv('SPATIALA_QUALIFIED_PIPELINES', '').split(',') if v.strip()}
                    if params.pipeline_type not in qualified:
                        raise ValueError('Pipeline is not qualified on this GPU queue; run bounded validation first')
                    source = job / 'input.png'
                    if not source.resolve().is_relative_to(store.root) or source.stat().st_size > 32 * 1024**2:
                        raise ValueError('Invalid staged input path or image exceeds 32 MiB')
                    if sha256_file(source) != body['input_sha256']:
                        raise ValueError('Staged input checksum mismatch')
                    image = _decode_uploaded_image(source.read_bytes())
                    if self.engine is None or isinstance(self.engine, Trellis2Engine):
                        import torch
                        policy = validate_cuda(torch, params.pipeline_type, params.texture_size)
                        monitor = DeviceMemory(directory / 'device-memory.json', torch.cuda,
                                               budget_bytes=policy['budget_bytes'])
                    with monitor if monitor is not None else nullcontext():
                        progress('loading_weights')
                        if self.engine is None:
                            self.engine = Trellis2Engine()
                        engine = self.engine
                        if engine.status != 'ready':
                            with timing.span('model_load'):
                                engine._load_worker()  # Synchronous: platform owns the whole execution.
                        if engine.status != 'ready':
                            raise RuntimeError('Model initialization failed: ' + str(engine.error))
                        metadata = {}
                        with timing.observe_export(), timing.observe_pipeline(engine), stage_geometry(directory, params), material_trace(directory, params), texture_replay_capture(directory, engine, params), texture_noise_probe(directory, engine, params):
                            with timing.span('generate_glb'):
                                engine.generate_glb(image, params, directory / 'generation.tmp.glb',
                                                    on_stage=progress, profile_dir=directory,
                                                    on_metadata=metadata.update)
                        timing.mark('generation_finished')
                    timing.mark('monitor_finished')
                    with timing.span('publish_glb'):
                        artifact = store.publish_glb(job_id, attempt, directory / 'generation.tmp.glb')
                    timing.save(directory, engine)
                    profiles = sorted(directory.glob('profile-*'))
                    result = {'schema_version': SCHEMA_VERSION, 'status': 'completed',
                        'job_id': job_id, 'attempt_id': attempt, 'request_fingerprint': fp,
                        'requested_pipeline': params.pipeline_type,
                        'decoded_resolution': metadata['decoded_resolution'],
                        'revision': os.getenv('SPATIALA_REVISION', 'unknown'),
                        'artifact': artifact, 'profile_prefix':
                            profiles[-1].relative_to(store.root).as_posix() + '/' if profiles else None,
                        'seconds': time.monotonic() - started}
                    if monitor is not None:
                        report = monitor.report
                        result['device_memory'] = {
                            'key': (directory / 'device-memory.json').relative_to(store.root).as_posix(),
                            'peak_device_used_bytes': report['peak_device_used_bytes'],
                            'budget_bytes': report['budget_bytes'],
                            'peak_stage': report['peak_stage'],
                            'sample_count': report['sample_count'],
                        }
                    # Commit point: all artifacts/profiles and engine cleanup finished first.
                    publish_json(job / 'manifest.json', result)
                    return result
                except Exception as error:
                    # An I/O failure must still be visible as a queue failure, even if status cannot be written.
                    try:
                        publish_json(job / 'status.json', {'schema_version': SCHEMA_VERSION,
                            'job_id': job_id, 'request_fingerprint': fp, 'attempt_id': attempt,
                            'status': 'FAILED', 'error': str(error)[:2000]})
                    except OSError:
                        pass
                    raise


def main():
    import runpod as sdk
    if os.getenv("SPATIALA_TRANSPORT", "runpod_queue_s3") in ("runpod_queue_stream", "runpod_queue_drive"):
        if __package__:
            from .stream_worker import StreamWorker
        else:
            from stream_worker import StreamWorker
        # A generator FUNCTION, not a callable instance, for SDK generator detection.
        worker = StreamWorker()
        def handler(event):
            yield from worker(event)
        sdk.serverless.start({"handler": handler, "concurrency_modifier": lambda _: 1,
                              "return_aggregate_stream": False})
    else:
        worker = QueueWorker()
        sdk.serverless.start({'handler': worker, 'concurrency_modifier': lambda _: 1})


if __name__ == '__main__':
    main()
