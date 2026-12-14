"""Test 58: isolated queue-only matched high-shape guidance and integration intervention."""
from __future__ import annotations
import gc
import os
import time
from pathlib import Path
from unittest.mock import patch

MODE = 'cavity-high-shape-schedule-test58'
JOB = 'e8a41de94ee743e88eb2cc65fb4b7b1f'
INDEX_SHA = '31719d7b72fdcbf1c8a9b8902493a3d76876556bc7ce80803d4191a6776ec346'
BASE_PARAMS = dict(steps=12, guidance_strength=7.5, guidance_rescale=0.5,
                   guidance_interval=[0.6, 1.0], rescale_t=3.0)
VARIANTS = {'baseline': {}, 'full_guidance': {'guidance_interval': [0.0, 1.0]},
            'refined_steps': {'steps': 24}}
STAGES = ['environment'] + [s for label in VARIANTS for s in (label+'_sample', label+'_raw')]


def canonical_params(params):
    p = dict(params)
    if 'guidance_interval' in p:
        p['guidance_interval'] = list(p['guidance_interval'])
    return p


def schedule(params):
    import numpy as np
    t = np.linspace(1, 0, params['steps'] + 1)
    r = params['rescale_t']
    t = (r*t/(1+(r-1)*t)).tolist()
    lo, hi = params['guidance_interval']
    return [dict(t=a, t_prev=b, effective_cfg=params['guidance_strength'] if lo<=a<=hi else 1.0)
            for a,b in zip(t[:-1],t[1:],strict=True)]
FLAGS = dict(SPATIALA_WORKER_MODE='queue', SPATIALA_GPU_TIER='48',
    SPATIALA_QUALIFIED_PIPELINES='1536_cascade', SPATIALA_MEMORY_ONLY='1',
    SPATIALA_RELEASE_UPSAMPLE_CACHE='0', SPATIALA_1536_SPARSE_SDPA='1',
    SPATIALA_VANILLA_EXPORT='0', SPATIALA_CAVITY_TRACE='1',
    SPATIALA_CAVITY_TEST58='1', SPATIALA_MEM_PROFILE='0',
    SPATIALA_GEOMETRY_TRACE='0', SPATIALA_GEOMETRY_DEPTH='0', SPATIALA_DUAL_GRID_ROI='0')
FLAGS.update({f'SPATIALA_CAVITY_TEST{n}':'0' for n in ('2','3','7','7B','8','9','10','11','13','17B','22','24','55')})


def dependencies():
    if __package__:
        from . import cavity_test3 as t3
    else:
        import cavity_test3 as t3
    return t3


def require(ok, message):
    if not ok:
        raise ValueError(message)


class BaselineMismatch(ValueError):
    pass


def identity(input_sha, params, source, index_sha):
    return dependencies().fingerprint(input_sha, dict(params=params, diagnostic=MODE,
        source_job_id=source, source_index_sha256=index_sha,
        base_sampler_params=BASE_PARAMS, variants=VARIANTS, rng_policy='fixed_original_noise_and_rng_v1'))


def validate_request(body, schema):
    require(isinstance(body, dict) and set(body)=={'schema_version','diagnostic','client_job_id','source_job_id','source_index_sha256'}
            and type(body['schema_version']) is int and body['schema_version']==schema
            and body['diagnostic']==MODE and body['source_job_id']==JOB
            and body['source_index_sha256']==INDEX_SHA and body['client_job_id']!=JOB,
            'Invalid Test 58 request')


def gpu_experiment(engine, ref, arrays, trace, monitor):
    t3 = dependencies()
    exact, high_rng_state, parity = t3.exact, t3.high_rng_state, t3.parity
    region_metrics, compare_regions = t3.region_metrics, t3.compare_regions
    runtime_provenance, windows = t3.runtime_provenance, t3.windows
    import torch
    import numpy as np
    import memory_only
    from trellis2.modules.attention import config as dense
    from trellis2.modules.sparse import config as sparse
    low, high, original_cond = arrays
    require(int(ref.params['seed']) == 42, 'Expected historical seed 42')
    require(engine.low_vram and dense.BACKEND == 'flash_attn' and sparse.ATTN == 'flash_attn'
            and torch.get_default_dtype() == torch.float32, 'Unexpected model context')
    p = engine._pipeline
    current = runtime_provenance()
    old = ref.stage('environment')
    hub = Path(os.environ.get('HF_HOME', '/runpod-volume/hf_cache')) / 'hub'
    cached = {k: (hub/k/'refs/main').read_text().strip() for k in old.get('cached_revisions', {})
              if (hub/k/'refs/main').is_file()}
    matched = all(current.get(k) == old.get(k) for k in ('packages', 'sources')) and cached == old.get('cached_revisions', {})
    trace.rows.append(dict(stage='environment', gpu=engine.gpu_name, runtime=current, cached_revisions=cached, matched=matched))
    if not matched: raise BaselineMismatch('Historical runtime provenance mismatch')
    trace.rows[-1]['sampler_class'] = type(p.shape_slat_sampler).__name__
    trace.rows[-1]['base_sampler_params'] = canonical_params(p.shape_slat_sampler_params)
    if trace.rows[-1]['sampler_class']!='FlowEulerGuidanceIntervalSampler' or trace.rows[-1]['base_sampler_params']!=BASE_PARAMS:
        raise BaselineMismatch('Unexpected cached high-shape sampler configuration: '+str(trace.rows[-1]['base_sampler_params']))
    model = p.models['shape_slat_flow_model_1024']
    model_lr = p.models['shape_slat_flow_model_512']
    ss = p.models['sparse_structure_flow_model']
    require(low['feats'].shape[1] == model_lr.in_channels and high['feats'].shape[1] == model.in_channels,
            'Unexpected latent channels')
    source_seed = int(ref.params['seed'])
    baseline_state = high_rng_state(source_seed, (1, ss.in_channels, ss.resolution, ss.resolution, ss.resolution),
                                  (len(low['coords']), model_lr.in_channels))

    baseline_generator = torch.Generator(device='cpu'); baseline_generator.set_state(baseline_state)
    native_noise = torch.randn((len(high['coords']), model.in_channels), generator=baseline_generator, device='cpu', dtype=torch.float32).numpy()

    def sample(label):
        baseline = label == 'baseline'
        overrides = VARIANTS[label]
        expected_params = dict(BASE_PARAMS, **overrides)
        expected_steps = schedule(expected_params)
        monitor.mark(label+'_sample')
        started = time.monotonic()
        original = p.shape_slat_sampler.sample
        original_once = p.shape_slat_sampler.sample_once
        seen = []
        observed_steps = []
        def observed(flow, noise, *a, **kw):
            require(flow is model and not seen and not a, 'Unexpected sampler invocation')
            noise_check = exact(noise.feats.detach().cpu().numpy(), native_noise)
            coord_check = exact(noise.coords.detach().cpu().numpy(), high['coords'])
            require(noise_check['exact'] and coord_check['exact'], 'Historical noise or coordinates differ')
            effective = canonical_params({k:kw[k] for k in BASE_PARAMS})
            require(effective==expected_params, 'Sampler parameter mismatch')
            for k,v in original_cond.items():
                require(exact(kw[k].detach().cpu().numpy(),v)['exact'], 'Conditioning changed: '+k)
            seen.append(dict(noise=noise_check, coords=coord_check, sampler_params=effective))
            return original(flow, noise, *a, **kw)
        def observed_once(flow, x_t, t, t_prev, *a, **kw):
            i = len(observed_steps)
            require(i<len(expected_steps) and flow is model, 'Unexpected integration step')
            expected = expected_steps[i]
            lo,hi = kw['guidance_interval']
            actual = dict(t=float(t),t_prev=float(t_prev),effective_cfg=float(kw['guidance_strength']) if lo<=t<=hi else 1.0)
            require(actual==expected, 'Actual integration schedule differs')
            observed_steps.append(actual)
            return original_once(flow,x_t,t,t_prev,*a,**kw)
        print('Test 58 sampling', label, expected_params, flush=True)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]), patch.object(p.shape_slat_sampler,'sample',observed), patch.object(p.shape_slat_sampler,'sample_once',observed_once):
            torch.manual_seed(source_seed); torch.set_rng_state(baseline_state)
            c = torch.from_numpy(high['coords']).to(p.device)
            cond = {k: torch.from_numpy(v).to(p.device) for k,v in original_cond.items()}
            latent = p.sample_shape_slat(cond, model, c, sampler_params=overrides)
        require(len(seen)==1 and observed_steps==expected_steps, 'Sampler or schedule not fully observed')
        data = dict(coords=latent.coords.detach().cpu().numpy(), feats=latent.feats.detach().cpu().numpy())
        coord_check = exact(data['coords'], high['coords']); feat_check = exact(data['feats'], high['feats'])
        row = dict(stage=label+'_sample', seconds=time.monotonic()-started, sampler=seen[0], steps=observed_steps, coords=coord_check, latent=feat_check)
        trace.rows.append(row)
        require(coord_check['exact'] and np.isfinite(data['feats']).all(), 'Invalid high latent')
        trace.arrays(label+'-high.npz', **data)
        if baseline:
            trace.arrays('baseline-noise.npz',noise=native_noise,coords=high['coords'])
            if not feat_check['exact']: raise BaselineMismatch('Historical high latent does not reproduce exactly')
        del c, cond
        torch.cuda.empty_cache()
        return latent

    def decode(latent,label,reference=None):
        monitor.mark(label+'_raw'); started = time.monotonic()
        print('Test 58 decoding',label,flush=True)
        with memory_only.final_shape_decode():
            meshes, subs = p.decode_shape_slat(latent,1536)
        require(len(meshes)==1,'Expected one shape')
        mesh=meshes[0]
        row=dict(stage=label+'_raw',vertices=len(mesh.vertices),faces=len(mesh.faces),views={})
        metrics_by_view={}
        for view,(a,b,_,_,_) in zip(ref.config.views,trace.raster.layers(mesh.vertices,mesh.faces,windows(ref.config),max_local=0),strict=True):
            metrics=region_metrics(a,b,view,ref.config.thresholds)
            metrics_by_view[view.name]=metrics
            trace.arrays(label+'-raw-'+view.name+'.npz',depth=a,second=b)
            row['views'][view.name]=dict(metrics=metrics)
            if reference is None:
                row['views'][view.name]['source_parity']=parity(a,b,ref,view)
            else:
                row['views'][view.name]['changes']=compare_regions(reference[view.name],metrics,ref.config.thresholds)
        row['seconds']=time.monotonic()-started; trace.rows.append(row)
        if reference is None:
            old=ref.stage('raw_dual_grid')
            if not ((row['vertices'],row['faces'])==(old['vertices'],old['faces']) and
                    all(x['source_parity']['passed'] for x in row['views'].values())):
                raise BaselineMismatch('Historical raw geometry does not reproduce')
        del mesh,meshes,subs
        return metrics_by_view

    with torch.no_grad():
        latent=sample('baseline')
        reference=decode(latent,'baseline'); del latent
        gc.collect(); torch.cuda.empty_cache()
        for label in VARIANTS:
            if label=='baseline': continue
            latent=sample(label)
            decode(latent,label,reference); del latent
            gc.collect(); torch.cuda.empty_cache()

    return 'paired_schedule_intervention_completed'


def run(worker,event,body):
    t3 = dependencies()
    validate_request(body,t3.SCHEMA_VERSION)
    require(all(os.getenv(k)==v for k,v in FLAGS.items()), 'Test 58 endpoint flags do not match')
    job = t3.identifier(body['client_job_id'])
    with worker.lock:
        store = worker.store or t3.ArtifactStore(quota_bytes=int(os.environ['SPATIALA_VOLUME_QUOTA_BYTES']))
        src = store.job(JOB)
        manifest = t3.read(src/'manifest.json')
        require(manifest['job_id']==JOB,'Source manifest mismatch')
        t3.validate_manifest(manifest,JOB,manifest['request_fingerprint'])
        folder = (store.root/manifest['profile_prefix']).resolve()
        require(folder.is_relative_to(src.resolve()),'Invalid source profile path')
        ref = t3.Reference(folder,manifest,INDEX_SHA)
        require(t3.sha256_file(src/'input.png')==ref.input_sha,'Staged source image differs')
        fp = identity(ref.input_sha,ref.params,JOB,INDEX_SHA)
        dest = store.job(job)/'diagnostic-manifest.json'
        if dest.exists():
            result = t3.read(dest)
            require(result['request_fingerprint']==fp and result['diagnostic']==MODE,'Existing diagnostic differs')
            return result
        arrays = ref.preflight_arrays()
        store.headroom(minimum=2*1024**3+t3.BUDGET)
        with store.claim(job,fp,event.get('id')) as (attempt,directory):
            started = time.monotonic()
            trace = None
            try:
                import torch
                policy = t3.validate_cuda(torch,'1536_cascade')
                require('6000 ada' in policy['name'].lower(),'RTX 6000 Ada required')
                monitor = t3.DeviceMemory(directory/'device-memory.json',torch.cuda,budget_bytes=policy['budget_bytes'])
                with monitor:
                    monitor.mark('loading_weights')
                    if worker.engine is None:
                        worker.engine = t3.Trellis2Engine()
                    engine = worker.engine
                    if engine.status!='ready': engine._load_worker()
                    require(engine.status=='ready','Model initialization failed: '+str(engine.error))
                    trace = t3.CavityTrace(directory/'cavity-test58',ref.config,dict(
                        job_id=job,attempt_id=attempt,source_job_id=JOB,source_index_sha256=INDEX_SHA,
                        request_fingerprint=fp,revision=os.getenv('SPATIALA_REVISION','unknown'),
                        source_revision=manifest['revision'],source_params=ref.params,
                        base_sampler_params=BASE_PARAMS,variants=VARIANTS,rng_policy='fixed_original_noise_and_rng_v1',
                        executed_stages='high-shape flow and raw shape decode only',
                        limitations=['Two sampler interventions on one input do not establish generalization.',
                            'Fixed coordinates and decoder; no topology repair, texture or final export.',
                            'Raw depth parity is not global mesh identity.']))
                    try:
                        outcome = gpu_experiment(engine,ref,arrays,trace,monitor)
                    except BaselineMismatch as error:
                        outcome = 'blocked_baseline'
                        trace.rows.append(dict(stage='baseline_gate',skipped=str(error)))
                    require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                trace.identity['outcome'] = outcome
                report = trace.finish(STAGES)
                require(report['complete']==(outcome=='paired_schedule_intervention_completed'),'Unexpected completion state')
                store.headroom()
                result = dict(schema_version=t3.SCHEMA_VERSION,status='diagnostic_completed',diagnostic=MODE,
                    outcome=outcome,complete=report['complete'],job_id=job,attempt_id=attempt,
                    source_job_id=JOB,source_index_sha256=INDEX_SHA,request_fingerprint=fp,
                    revision=os.getenv('SPATIALA_REVISION','unknown'),
                    profile_prefix=trace.directory.relative_to(store.root).as_posix()+'/',
                    index_sha256=t3.sha256_file(trace.directory/'index.json'),
                    seconds=time.monotonic()-started,device_memory=monitor.report)
                t3.publish_json(dest,result)
                return result
            except Exception as error:
                if worker.engine is not None:
                    try: worker.engine._release_vram(offload_models=True)
                    except Exception: pass
                    worker.engine=None
                # Preserve partial diagnostic artifacts without a completion manifest.
                if trace is not None and not (trace.directory/'report.json').exists():
                    try:
                        trace.identity['outcome']='failed'
                        trace.rows.append(dict(stage='failure',skipped=str(error)[:300]))
                        trace.finish(STAGES)
                    except Exception: pass
                t3.publish_json(store.job(job)/'status.json',dict(status='FAILED',job_id=job,
                    attempt_id=attempt,request_fingerprint=fp,error=str(error)[:2000]))
                raise
