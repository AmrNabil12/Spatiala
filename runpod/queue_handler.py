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
    from .geometry_audit import session as geometry_session
    from .geometry_quality import GeometryQualityError, enforce
    from .server import GenerationParams, Trellis2Engine, _decode_uploaded_image
    from pipeline.job_protocol import SCHEMA_VERSION, fingerprint, identifier, sha256_file
else:
    from device_memory import DeviceMemory
    from gpu_policy import validate_cuda
    from artifact_store import ArtifactStore, publish_json
    from geometry_audit import session as geometry_session
    from geometry_quality import GeometryQualityError, enforce
    from server import GenerationParams, Trellis2Engine, _decode_uploaded_image
    from job_protocol import SCHEMA_VERSION, fingerprint, identifier, sha256_file


class QueueWorker:
    def __init__(self, store=None, engine=None):
        self.store = store
        self.engine = engine
        self.lock = threading.Lock()
        self.partition_validated = False
        self.geometry_validated = False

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
                    if os.getenv('SPATIALA_GEOMETRY_PRESERVE') == '1' and os.getenv('SPATIALA_GEOMETRY_GATE') != '1':
                        raise ValueError("Experimental geometry preservation requires review gate")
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
                        if monitor is not None and not self.partition_validated and os.getenv('SPATIALA_VALIDATE_SPARSE_PARTITION') == '1':
                            progress('validating_sparse_partition')
                            if __package__:
                                from .sparse_partition_check import validate_native_partition
                            else:
                                from sparse_partition_check import validate_native_partition
                            validate_native_partition()
                            self.partition_validated = True
                            torch.cuda.empty_cache()
                        if monitor is not None and not self.geometry_validated and os.getenv('SPATIALA_GEOMETRY_PRESERVE') == '1':
                            progress('validating_geometry_native')
                            if __package__:
                                from .geometry_guard import validate_native_geometry
                            else:
                                from geometry_guard import validate_native_geometry
                            validate_native_geometry()
                            self.geometry_validated = True
                            torch.cuda.empty_cache()
                        progress('loading_weights')
                        if self.engine is None:
                            self.engine = Trellis2Engine()
                        engine = self.engine
                        if engine.status != 'ready':
                            engine._load_worker()  # Synchronous: platform owns the whole execution.
                        if engine.status != 'ready':
                            raise RuntimeError('Model initialization failed: ' + str(engine.error))
                        metadata = {}
                        with geometry_session(directory, {'job_id':job_id,'attempt_id':attempt,
                                'revision':os.getenv('SPATIALA_REVISION','unknown'),
                                'input_sha256':body['input_sha256'],'params':params.model_dump(),
                                'gpu':policy if monitor is not None else None}, store.headroom) as audit:
                            engine.generate_glb(image, params, directory / 'generation.tmp.glb',
                                                on_stage=progress, profile_dir=directory,
                                                on_metadata=metadata.update)
                            if audit is not None:
                                audit.report['metadata'].update(metadata)
                                progress('auditing_exported_geometry')
                                audit.glb(directory / 'generation.tmp.glb')
                    if audit is not None:
                        result_quality = audit.finish(monitor.report if monitor is not None else None)
                        if not result_quality['structural_pass'] or os.getenv('SPATIALA_GEOMETRY_GATE') == '1':
                            os.replace(directory / 'generation.tmp.glb', directory / 'review.glb')
                            enforce(result_quality)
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
                    if audit is not None:
                        result['geometry_quality'] = {'key':(directory/'geometry-quality.json').relative_to(store.root).as_posix(),
                            'structural_pass':result_quality['structural_pass'],'quality_qualified':False}
                    # Commit point: all artifacts/profiles and engine cleanup finished first.
                    publish_json(job / 'manifest.json', result)
                    return result
                except Exception as error:
                    # An I/O failure must still be visible as a queue failure, even if status cannot be written.
                    try:
                        publish_json(job / 'status.json', {'schema_version': SCHEMA_VERSION,
                            'job_id': job_id, 'request_fingerprint': fp, 'attempt_id': attempt,
                            'status': 'FAILED', 'error': str(error)[:2000],
                            **({'reason':'FAILED_QUALITY'} if isinstance(error,GeometryQualityError) else {})})
                    except OSError:
                        pass
                    raise


def main():
    import runpod as sdk
    worker = QueueWorker()
    sdk.serverless.start({'handler': worker, 'concurrency_modifier': lambda _: 1})


if __name__ == '__main__':
    main()
