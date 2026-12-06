"""Synchronous RunPod queue handler. No HTTP serving or artifact download in the GPU lifecycle."""
import json
from contextlib import nullcontext
import os
from pathlib import Path
import threading
import time

if __package__:
    from .device_memory import DeviceMemory
    from .gpu_policy import validate_cuda
    from .artifact_store import ArtifactStore, publish_json
    from .server import GenerationParams, Trellis2Engine, _decode_uploaded_image
    from pipeline.job_protocol import SCHEMA_VERSION, fingerprint, identifier, sha256_file
else:
    from device_memory import DeviceMemory
    from gpu_policy import validate_cuda
    from artifact_store import ArtifactStore, publish_json
    from server import GenerationParams, Trellis2Engine, _decode_uploaded_image
    from job_protocol import SCHEMA_VERSION, fingerprint, identifier, sha256_file


class QueueWorker:
    def __init__(self, store=None, engine=None):
        self.store = store
        self.engine = engine
        self.lock = threading.Lock()
        self.memory_only_validated = False

    def __call__(self, event):
        body = event.get('input')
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
            store.headroom()
            with store.claim(job_id, fp, event.get('id')) as (attempt, directory):
                job = store.job(job_id)
                monitor = None
                def progress(stage):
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
                        policy = validate_cuda(torch, params.pipeline_type)
                        monitor = DeviceMemory(directory / 'device-memory.json', torch.cuda,
                                               budget_bytes=policy['budget_bytes'])
                    with monitor if monitor is not None else nullcontext():
                        if monitor is not None and not self.memory_only_validated:
                            if __package__:
                                from .memory_only import enabled, validate_native_forward_cache
                            else:
                                from memory_only import enabled, validate_native_forward_cache
                            if enabled():
                                progress('validating_native_forward_cache')
                                validate_native_forward_cache()
                                torch.cuda.empty_cache()
                                self.memory_only_validated = True
                        progress('loading_weights')
                        if self.engine is None:
                            self.engine = Trellis2Engine()
                        engine = self.engine
                        if engine.status != 'ready':
                            engine._load_worker()  # Synchronous: platform owns the whole execution.
                        if engine.status != 'ready':
                            raise RuntimeError('Model initialization failed: ' + str(engine.error))
                        metadata = {}
                        engine.generate_glb(image, params, directory / 'generation.tmp.glb',
                                            on_stage=progress, profile_dir=directory,
                                            on_metadata=metadata.update)
                    artifact = store.publish_glb(job_id, attempt, directory / 'generation.tmp.glb')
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
    worker = QueueWorker()
    sdk.serverless.start({'handler': worker, 'concurrency_modifier': lambda _: 1})


if __name__ == '__main__':
    main()
