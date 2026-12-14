"""Test 68: lossless full-object atlas capture for offline proposal analysis.

Two saved latent decodes. No automatic edits, sampling, or post-processing.
Historical crop parity is mandatory; every complete atlas layer is exported.
"""
from __future__ import annotations
import gc
import os
import time
from pathlib import Path
import numpy as np

if __package__:
    from . import cavity_test64 as prior
else:
    import cavity_test64 as prior

MODE='cavity-decoder-atlas-capture-test68'
JOB, INDEX_SHA, GUIDE_JOB, GUIDE_INDEX = prior.JOB, prior.INDEX_SHA, prior.GUIDE_JOB, prior.GUIDE_INDEX
GuideReference, validate_manifest58 = prior.GuideReference, prior.validate_manifest58
require, array_sha, BaselineMismatch, dependencies = prior.require, prior.array_sha, prior.BaselineMismatch, prior.dependencies
atlas_views = prior.atlas_views
FLAGS=dict(prior.FLAGS,SPATIALA_CAVITY_TEST64='0',SPATIALA_CAVITY_TEST68='1')
SPEC=dict(prior.SPEC, capture='lossless_float32_first_second_full_atlas_v1',selection='offline_only')
VARIANTS=('baseline','full_guidance')
STAGES=['environment']+[label+'_raw' for label in VARIANTS]

def identity(input_sha,params,source,index_sha):
    return dependencies().fingerprint(input_sha,dict(params=params,diagnostic=MODE,
        source_job_id=source,source_index_sha256=index_sha,guide_job_id=GUIDE_JOB,
        guide_index_sha256=GUIDE_INDEX,proposal_spec=SPEC,variants=VARIANTS))


def validate_request(body,schema):
    require(isinstance(body,dict) and set(body)=={'schema_version','diagnostic','client_job_id','source_job_id','source_index_sha256'}
            and type(body['schema_version']) is int and body['schema_version']==schema
            and body['diagnostic']==MODE and body['source_job_id']==JOB
            and body['source_index_sha256']==INDEX_SHA and body['client_job_id'] not in (JOB,GUIDE_JOB),'Invalid Test 68 request')


def capture_layers(trace,label,name,a,b,shape):
    require(a.shape==b.shape==shape and a.dtype==b.dtype==np.float32,
            'Unexpected atlas depth metadata')
    require(np.all(np.isfinite(a)|np.isposinf(a)) and np.all(np.isfinite(b)|np.isposinf(b)),
            'Invalid depth layer values')
    require(not np.any(np.isfinite(b)&~np.isfinite(a)), 'Second hit without first hit')
    trace.arrays(label+'-atlas-'+name+'.npz',depth=a,second=b)
    return dict(first_hits=int(np.isfinite(a).sum()),second_hits=int(np.isfinite(b).sum()),
        depth_sha256=array_sha(a),second_sha256=array_sha(b))


def gpu_experiment(engine,ref,guide,trace,monitor):
    t3=dependencies()
    import torch
    import memory_only
    from trellis2.modules.sparse import SparseTensor
    p=engine._pipeline; current=t3.runtime_provenance(); old=ref.stage('environment')
    hub=Path(os.environ.get('HF_HOME','/runpod-volume/hf_cache'))/'hub'
    cached={k:(hub/k/'refs/main').read_text().strip() for k in old.get('cached_revisions',{}) if (hub/k/'refs/main').is_file()}
    matched=all(current.get(k)==old.get(k) for k in ('packages','sources')) and cached==old.get('cached_revisions',{})
    trace.rows.append(dict(stage='environment',gpu=engine.gpu_name,runtime=current,cached_revisions=cached,matched=matched))
    if not matched or not engine.low_vram: raise BaselineMismatch('Historical runtime or low-VRAM context differs')
    base,alt=guide.base,guide.guide; coords=base['coords']; prior.coordinate_grid(coords)
    atlas=atlas_views(); trace.identity['atlas_views']=[dict(name=n,heldout=h,matrix=v[0].tolist(),size=v[1],near=v[3],far=v[4]) for n,h,v in atlas]
    reference=None
    with torch.no_grad():
        for label in VARIANTS:
            feats,intervention=prior.intervene(label,base['feats'],alt['feats'],{})
            monitor.mark(label+'_raw'); start=time.monotonic()
            print('Test 68 decoding',label,intervention['changed_tokens'],'changed tokens',flush=True)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(42)
                latent=SparseTensor(torch.from_numpy(feats).to(p.device),torch.from_numpy(coords.copy()).to(p.device))
                require(t3.exact(latent.feats.detach().cpu().numpy(),feats)['exact'] and t3.exact(latent.coords.detach().cpu().numpy(),coords)['exact'],'Decoder input changed')
                with memory_only.final_shape_decode(): meshes,subs=p.decode_shape_slat(latent,1536)
            require(len(meshes)==1,'Expected one shape'); mesh=meshes[0]
            row=dict(stage=label+'_raw',intervention=intervention,vertices=len(mesh.vertices),faces=len(mesh.faces),views={},atlas={})
            maps={}
            # Historical crop measurements are evaluation only, never proposal input.
            for view,(a,b,_,_,_) in zip(ref.config.views,trace.raster.layers(mesh.vertices,mesh.faces,t3.windows(ref.config),max_local=0),strict=True):
                metrics=t3.region_metrics(a,b,view,ref.config.thresholds); maps[view.name]=metrics
                trace.arrays(label+'-raw-'+view.name+'.npz',depth=a,second=b)
                info=dict(metrics=metrics); row['views'][view.name]=info
                if reference is not None: info['changes']=t3.compare_regions(reference[view.name],metrics,ref.config.thresholds)
                if label in ('baseline','full_guidance'):
                    ra,rb=guide.raw(label,view.name)
                    info['guide_parity']=dict(first=t3.depth_comparison(ra,a),second=t3.depth_comparison(rb,b),exact=bool(np.array_equal(ra,a) and np.array_equal(rb,b)))
                    if label=='baseline': info['source_parity']=t3.parity(a,b,ref,view)
            if label in ('baseline','full_guidance'):
                historic=guide.stage(label+'_raw')
                if (row['vertices'],row['faces'])!=(historic['vertices'],historic['faces']) or not all(v['guide_parity']['exact'] for v in row['views'].values()):
                    raise BaselineMismatch('Saved '+label+' decoder output does not reproduce exactly')
                if label=='baseline':
                    historic=ref.stage('raw_dual_grid')
                    if (row['vertices'],row['faces'])!=(historic['vertices'],historic['faces']) or not all(v['source_parity']['exact'] for v in row['views'].values()):
                        raise BaselineMismatch('Test 2 raw baseline does not reproduce exactly')
                    reference=maps
            # Full depth arrays (including no-hit pixels and held-out cameras).
            # Compression and CavityTrace enforce the original evidence budget.
            for j in range(0,len(atlas),6):
                chunk=atlas[j:j+6]
                print('Test 68 atlas',label,j,'/',len(atlas),flush=True)
                for (name,held,view),(a,b,_,_,_) in zip(chunk,trace.raster.layers(mesh.vertices,mesh.faces,[v for _,_,v in chunk],max_local=0),strict=True):
                    info=capture_layers(trace,label,name,a,b,(view[2],view[1]))
                    info['heldout']=held; row['atlas'][name]=info
            row['seconds']=time.monotonic()-start; trace.rows.append(row)
            del latent,mesh,meshes,subs,feats
            gc.collect(); torch.cuda.empty_cache()
    return 'paired_atlas_capture_completed'

def run(worker,event,body):
    t3 = dependencies()
    validate_request(body,t3.SCHEMA_VERSION)
    require(all(os.getenv(k)==v for k,v in FLAGS.items()), 'Test 68 endpoint flags do not match')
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
        gsrc=store.job(GUIDE_JOB)
        gm=validate_manifest58(t3.read(gsrc/'diagnostic-manifest.json'))
        gfolder=(store.root/gm['profile_prefix']).resolve()
        require(gfolder.is_relative_to(gsrc.resolve()),'Guide profile path escapes job')
        guide=GuideReference(gfolder,gm)
        require(t3.exact(guide.base['coords'],arrays[1]['coords'])['exact'] and t3.exact(guide.base['feats'],arrays[1]['feats'])['exact'],'Guide baseline latent differs from Test 2')
        require(guide.report['config_sha256']==ref.config.digest(),'Guide view configuration differs')
        del arrays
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
                    trace = t3.CavityTrace(directory/'cavity-test68',ref.config,dict(
                        job_id=job,attempt_id=attempt,source_job_id=JOB,source_index_sha256=INDEX_SHA,
                        request_fingerprint=fp,revision=os.getenv('SPATIALA_REVISION','unknown'),
                        source_revision=manifest['revision'],source_params=ref.params,
                        guide_job_id=GUIDE_JOB,guide_index_sha256=GUIDE_INDEX,variants=VARIANTS,proposal_spec=SPEC,
                        executed_stages='two saved raw latent decodes and lossless full-object CPU atlas capture; no edits',
                        limitations=['No automatic proposal or latent modification is executed; all selection is offline.',
                            'Two unoriented depth layers do not establish material occupancy or semantic cavity intent.',
                            'Holdout cameras are saved but must not be used for proposal fitting.',
                            'No diffusion, topology repair, texture or final export; no global topology validation.']))
                    try:
                        outcome = gpu_experiment(engine,ref,guide,trace,monitor)
                    except BaselineMismatch as error:
                        outcome = 'blocked_baseline'
                        trace.rows.append(dict(stage='baseline_gate',skipped=str(error)))
                    require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                trace.identity['outcome'] = outcome
                report = trace.finish(STAGES)
                require(report['complete']==(outcome=='paired_atlas_capture_completed'),'Unexpected completion state')
                store.headroom()
                result = dict(schema_version=t3.SCHEMA_VERSION,status='diagnostic_completed',diagnostic=MODE,
                    outcome=outcome,complete=report['complete'],job_id=job,attempt_id=attempt,
                    source_job_id=JOB,source_index_sha256=INDEX_SHA,guide_job_id=GUIDE_JOB,guide_index_sha256=GUIDE_INDEX,request_fingerprint=fp,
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
