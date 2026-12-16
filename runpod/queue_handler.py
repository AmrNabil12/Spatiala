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

    def __call__(self, event):
        body = event.get('input')
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-material-capture-test341':
            if __package__:
                from .cavity_test341 import run
            else:
                from cavity_test341 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-decoder-support-test255':
            if __package__:
                from .cavity_test255 import run
            else:
                from cavity_test255 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-encoder-only-test166':
            if __package__:
                from .cavity_test166 import run
            else:
                from cavity_test166 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-local-latent-test161':
            if __package__:
                from .cavity_test161 import run
            else:
                from cavity_test161 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-encoder-only-test156':
            if __package__:
                from .cavity_test156 import run
            else:
                from cavity_test156 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-encoder-only-test150':
            if __package__:
                from .cavity_test150 import run
            else:
                from cavity_test150 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-encoder-only-test144':
            if __package__:
                from .cavity_test144 import run
            else:
                from cavity_test144 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-image-assisted-support-test114':
            if __package__:
                from .cavity_test114 import run
            else:
                from cavity_test114 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-thin-support-test107':
            if __package__:
                from .cavity_test107 import run
            else:
                from cavity_test107 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-high-shape-support-test102':
            if __package__:
                from .cavity_test102 import run
            else:
                from cavity_test102 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-independent-baseline-test87':
            if __package__:
                from .cavity_test87 import run
            else:
                from cavity_test87 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-raw-mesh-capture-test73':
            if __package__:
                from .cavity_test73 import run
            else:
                from cavity_test73 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-decoder-atlas-capture-test68':
            if __package__:
                from .cavity_test68 import run
            else:
                from cavity_test68 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-decoder-atlas-test64':
            if __package__:
                from .cavity_test64 import run
            else:
                from cavity_test64 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-decoder-locality-test61':
            if __package__:
                from .cavity_test61 import run
            else:
                from cavity_test61 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-high-shape-schedule-test58':
            if __package__:
                from .cavity_test58 import run
            else:
                from cavity_test58 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-high-shape-noise-test55':
            if __package__:
                from .cavity_test55 import run
            else:
                from cavity_test55 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-native-dc-selective-test24':
            if __package__:
                from .cavity_test24 import run
            else:
                from cavity_test24 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-native-dc-census-test22':
            if __package__:
                from .cavity_test22 import run
            else:
                from cavity_test22 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-native-simplification-test17b':
            if __package__:
                from .cavity_test17b import run
            else:
                from cavity_test17b import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-native-dc-neighborhoods-test13':
            if __package__:
                from .cavity_test13 import run
            else:
                from cavity_test13 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-native-dc-components-test11':
            if __package__:
                from .cavity_test11 import run
            else:
                from cavity_test11 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-native-dc-ambiguity-test10':
            if __package__:
                from .cavity_test10 import run
            else:
                from cavity_test10 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-native-topology-test9':
            if __package__:
                from .cavity_test9 import run
            else:
                from cavity_test9 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-native-cleanup-test8':
            if __package__:
                from .cavity_test8 import run
            else:
                from cavity_test8 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-native-remesh-test7b':
            if __package__:
                from .cavity_test7b import run
            else:
                from cavity_test7b import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-native-remesh-test7':
            if __package__:
                from .cavity_test7 import run
            else:
                from cavity_test7 import run
            return run(self,event,body)
        if isinstance(body,dict) and body.get('diagnostic') == 'cavity-upstream-test3':
            if __package__:
                from .cavity_test3 import run
            else:
                from cavity_test3 import run
            return run(self,event,body)
        if isinstance(body,dict) and 'diagnostic' in body:
            if __package__:
                from .decoder_diagnostic_job import run
            else:
                from decoder_diagnostic_job import run
            return run(self,event,body)
        config = None
        if isinstance(body, dict) and 'cavity' in body:
            if os.getenv('SPATIALA_CAVITY_TRACE') != '1':
                raise ValueError('Cavity diagnostics disabled')
            if __package__:
                from .cavity_depth import Config, BUDGET
            else:
                from cavity_depth import Config, BUDGET
            body = body.copy()
            config = Config.model_validate(body.pop('cavity'))
        if not isinstance(body, dict) or set(body) != {'schema_version', 'client_job_id', 'input_sha256', 'params'}:
            raise ValueError('Queue input requires schema_version, client_job_id, input_sha256 and params only')
        if type(body['schema_version']) is not int or body['schema_version'] != SCHEMA_VERSION:
            raise ValueError('Unsupported queue schema version')
        job_id = identifier(body['client_job_id'])
        params = GenerationParams.model_validate(body['params'])
        fp = fingerprint(body['input_sha256'], params.model_dump())
        if config and (params.pipeline_type != '1536_cascade' or not params.remesh or not params.preprocess_image):
            raise ValueError('Stage trace requires the qualified preprocessed remeshed cascade')
        with self.lock:
            store = self.store or ArtifactStore(quota_bytes=int(os.environ['SPATIALA_VOLUME_QUOTA_BYTES']))
            existing = store.completion(job_id, fp)
            if existing is not None:
                if existing.get('cavity_config_sha256') != (config.digest() if config else None):
                    raise ValueError('Job already exists with a different diagnostic configuration')
                return existing
            if config:
                store.headroom(2 * 1024**3 + BUDGET + 256 * 1024**2)
            else:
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
                        if config and '6000 ada' not in policy['name'].lower():
                            raise ValueError('Test 1 requires RTX 6000 Ada')
                        monitor = DeviceMemory(directory / 'device-memory.json', torch.cuda,
                                               budget_bytes=policy['budget_bytes'])
                    with monitor if monitor is not None else nullcontext():
                        progress('loading_weights')
                        if self.engine is None:
                            self.engine = Trellis2Engine()
                        engine = self.engine
                        if engine.status != 'ready':
                            engine._load_worker()  # Synchronous: platform owns the whole execution.
                        if engine.status != 'ready':
                            raise RuntimeError('Model initialization failed: ' + str(engine.error))
                        metadata = {}
                        options = {}
                        if config:
                            identity = dict(job_id=job_id, attempt_id=attempt, request_fingerprint=fp,
                                            input_sha256=body['input_sha256'], params=params.model_dump(),
                                            revision=os.getenv('SPATIALA_REVISION', 'unknown'))
                            options['cavity'] = dict(config=config, identity=identity)
                        engine.generate_glb(image, params, directory / 'generation.tmp.glb',
                                            on_stage=progress, profile_dir=directory,
                                            on_metadata=metadata.update, **options)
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
                    if config:
                        profile = profiles[-1]
                        report = json.loads((profile / 'report.json').read_text())
                        result.update(cavity_config_sha256=config.digest(),
                                      cavity_index_sha256=sha256_file(profile / 'index.json'),
                                      cavity_complete=report['complete'])
                        store.headroom()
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
