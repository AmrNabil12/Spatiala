"""Test 61: matched, decoder-only latent intervention on saved Test 58 evidence.
The cap-neighborhood selection is an attribution oracle, not a production detector.
"""
from __future__ import annotations
import gc
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np

MODE='cavity-decoder-locality-test61'
JOB='e8a41de94ee743e88eb2cc65fb4b7b1f'
INDEX_SHA='31719d7b72fdcbf1c8a9b8902493a3d76876556bc7ce80803d4191a6776ec346'
GUIDE_JOB='ffd2c92a4773445ab1d87f97c98bacb8'
GUIDE_ATTEMPT='2ae79fd3cc2549ed9397e4d91d9b68b3'
GUIDE_REVISION='281301a74bfde65cc7164205aa1f2189bbdce0f2'
GUIDE_INDEX='8bf5773fbf4670a6d8033d69b2e14c4292041637b1f67cc5e439a8807bc95242'
GUIDE_FINGERPRINT='f6f89a1579e013187fffbd6f670c9c631f236d1ae650cdaac3b24cc383777613'
BASE_LATENT_SHA='31aa4bc4f944a70a9eb7ec33e0dd4e5d60217a71d0583d464153f6febc5f946a'
GUIDE_LATENT_SHA='ab4f664eda26a937bf03d7883f32517872f959495790b556079d3a1737875c62'
COORD_SHA='e7c35bfea17c23ead98de33a3a6fbae3168448d3d893c68f0b0ade9bba5edf1b'
# Exact 96-grid ancestors of the 1749 Test 4 oracle flags, derived in Test 57.
CAP_ANCESTORS=tuple([(7,y,46) for y in range(90,95)]+[(8,y,z) for y in range(90,95) for z in range(46,49)])
VARIANTS={'baseline':('baseline',None), 'full_guidance':('guided',None),
          'local0':('transplant',0), 'local1':('transplant',1), 'local3':('transplant',3),
          'reverse3':('reverse',3), 'global_extrap2':('extrapolate',2)}
STAGES=['environment']+[label+'_raw' for label in VARIANTS]
FLAGS=dict(SPATIALA_WORKER_MODE='queue',SPATIALA_GPU_TIER='48',
    SPATIALA_QUALIFIED_PIPELINES='1536_cascade',SPATIALA_MEMORY_ONLY='1',
    SPATIALA_RELEASE_UPSAMPLE_CACHE='0',SPATIALA_1536_SPARSE_SDPA='1',
    SPATIALA_VANILLA_EXPORT='0',SPATIALA_CAVITY_TRACE='1',SPATIALA_CAVITY_TEST61='1',
    SPATIALA_MEM_PROFILE='0',SPATIALA_GEOMETRY_TRACE='0',SPATIALA_GEOMETRY_DEPTH='0',SPATIALA_DUAL_GRID_ROI='0')
FLAGS.update({f'SPATIALA_CAVITY_TEST{n}':'0' for n in ('2','3','7','7B','8','9','10','11','13','17B','22','24','55','58')})


def dependencies():
    if __package__:
        from . import cavity_test3 as t3
    else:
        import cavity_test3 as t3
    return t3


def require(ok,message):
    if not ok: raise ValueError(message)


class BaselineMismatch(ValueError):
    pass


def identity(input_sha,params,source,index_sha):
    return dependencies().fingerprint(input_sha,dict(params=params,diagnostic=MODE,
        source_job_id=source,source_index_sha256=index_sha,guide_job_id=GUIDE_JOB,
        guide_index_sha256=GUIDE_INDEX,cap_ancestors=CAP_ANCESTORS,variants=VARIANTS,
        locality_metric='chebyshev_96grid_v1'))


def validate_request(body,schema):
    require(isinstance(body,dict) and set(body)=={'schema_version','diagnostic','client_job_id','source_job_id','source_index_sha256'}
            and type(body['schema_version']) is int and body['schema_version']==schema
            and body['diagnostic']==MODE and body['source_job_id']==JOB
            and body['source_index_sha256']==INDEX_SHA and body['client_job_id'] not in (JOB,GUIDE_JOB),'Invalid Test 61 request')


def array_sha(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def validate_manifest58(m):
    require(isinstance(m,dict) and m.get('status')=='diagnostic_completed' and m.get('diagnostic')=='cavity-high-shape-schedule-test58'
            and m.get('outcome')=='paired_schedule_intervention_completed' and m.get('complete') is True
            and m.get('job_id')==GUIDE_JOB and m.get('attempt_id')==GUIDE_ATTEMPT
            and m.get('revision')==GUIDE_REVISION and m.get('index_sha256')==GUIDE_INDEX
            and m.get('request_fingerprint')==GUIDE_FINGERPRINT and m.get('source_job_id')==JOB
            and m.get('source_index_sha256')==INDEX_SHA
            and m.get('profile_prefix')==f'queue-jobs/{GUIDE_JOB}/attempts/{GUIDE_ATTEMPT}/cavity-test58/'
            and m.get('device_memory',{}).get('observed_within_budget') is True,'Test 58 source manifest mismatch')
    return m


def validate_arrays(base,guide):
    for a,sha in ((base,BASE_LATENT_SHA),(guide,GUIDE_LATENT_SHA)):
        require(set(a)=={'coords','feats'} and a['coords'].dtype==np.int32 and a['coords'].shape==(28975,4)
                and a['feats'].dtype==np.float32 and a['feats'].shape==(28975,32)
                and np.isfinite(a['feats']).all() and array_sha(a['coords'])==COORD_SHA
                and array_sha(a['feats'])==sha,'Test 58 latent checksum or metadata mismatch')
    require(np.array_equal(base['coords'],guide['coords']),'Test 58 coordinate mismatch')


class GuideReference:
    """Strictly pinned prior job and hash-checked evidence. No arbitrary file paths."""
    def __init__(self,folder,manifest):
        self.folder=Path(folder).resolve(); self.manifest=validate_manifest58(manifest)
        ip=self.folder/'index.json'; require(ip.stat().st_size<=1024**2,'Guide index size')
        data=ip.read_bytes(); require(hashlib.sha256(data).hexdigest()==GUIDE_INDEX,'Guide index hash mismatch')
        self.index=json.loads(data)
        require(len(self.index)==23 and all(type(m['bytes']) is int and 0<=m['bytes']<=128*1024**2 for m in self.index.values())
                and sum(m['bytes'] for m in self.index.values())<=128*1024**2,'Invalid guide evidence inventory')
        for name in self.index: self.checked(name)
        self.report=json.loads(self.checked('report.json').read_bytes())
        for k in ('job_id','attempt_id','revision','request_fingerprint','source_index_sha256','outcome','complete'):
            require(self.report[k]==manifest[k],'Guide report identity mismatch: '+k)
        self.base=self.array('baseline-high.npz'); self.guide=self.array('full_guidance-high.npz'); validate_arrays(self.base,self.guide)
        require(self.stage('baseline_sample')['latent']['exact'] and self.stage('full_guidance_sample')['coords']['exact'], 'Guide baseline parity not passed')
        require(self.stage('baseline_sample')['sampler']['noise']['sha256']==self.stage('full_guidance_sample')['sampler']['noise']['sha256'],'Guide noise differs')
        require(all(v['source_parity']['exact'] for v in self.stage('baseline_raw')['views'].values()),'Guide raw baseline mismatch')

    def checked(self,name):
        import re
        require(re.fullmatch(r'[A-Za-z0-9_-]+\.(?:json|npz|png|txt)',name) and name in self.index,'Invalid guide artifact name')
        path=(self.folder/name).resolve(); m=self.index[name]
        require(path.is_relative_to(self.folder) and path.stat().st_size==m['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==m['sha256'],'Guide checksum mismatch: '+name)
        return path

    def array(self,name):
        with np.load(self.checked(name),allow_pickle=False) as z: return {k:z[k] for k in z.files}

    def stage(self,name):
        rows=[r for r in self.report['stages'] if r['stage']==name]
        require(len(rows)==1 and 'skipped' not in rows[0],'Missing guide stage '+name)
        return rows[0]

    def raw(self,label,view):
        require(label in ('baseline','full_guidance'),'Unexpected guide reference label')
        a=self.array(label+'-raw-'+view+'.npz'); return a['depth'],a['second']


def locality(coords,seeds=CAP_ANCESTORS):
    require(coords.ndim==2 and coords.shape[1]==4 and np.issubdtype(coords.dtype,np.integer)
            and np.all(coords[:,0]==0),'Invalid sparse coordinates')
    xyz=coords[:,1:].astype(np.int32); seeds=np.asarray(seeds,np.int32)
    require(seeds.ndim==2 and seeds.shape[1]==3 and len(seeds)>0,'Invalid oracle seed cells')
    # The 20 oracle ancestors must be present. Only existing occupied support is edited.
    dist=np.min(np.max(np.abs(xyz[:,None,:]-seeds[None,:,:]),axis=2),axis=1)
    require(int((dist==0).sum())==len(seeds),'Missing or duplicate oracle cell')
    return dist


def intervene(label,base,guide,dist):
    require(label in VARIANTS and base.shape==guide.shape and base.dtype==guide.dtype==np.float32 and dist.shape==(len(base),),'Invalid intervention inputs')
    kind,arg=VARIANTS[label]
    if kind=='baseline': out=base.copy()
    elif kind=='guided': out=guide.copy()
    elif kind=='transplant':
        out=base.copy(); out[dist<=arg]=guide[dist<=arg]
    elif kind=='reverse':
        out=guide.copy(); out[dist<=arg]=base[dist<=arg]
    elif kind=='extrapolate': out=base+np.float32(arg)*(guide-base)
    else: raise ValueError('Unknown variant')
    require(out.dtype==np.float32 and np.isfinite(out).all(),'Invalid intervention features')
    delta=np.sqrt(np.mean((out.astype(np.float64)-base)**2,axis=1))
    return out,dict(kind=kind,argument=arg,changed_tokens=int(np.count_nonzero(np.any(out!=base,axis=1))),
        tokens_differing_from_guided=int(np.count_nonzero(np.any(out!=guide,axis=1))),
        rms_delta_p05_p50_p95=np.quantile(delta,[.05,.5,.95]).tolist(),sha256=array_sha(out))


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
    base,alt=guide.base,guide.guide
    dist=locality(base['coords']); expected={0:20,1:98,3:340}
    require(all(int((dist<=r).sum())==n for r,n in expected.items()),'Oracle neighborhood census mismatch')
    trace.arrays('latent-locality.npz',coords=base['coords'],chebyshev_distance=dist)
    trace.identity['neighborhood_counts']={str(k):v for k,v in expected.items()}
    reference=None
    with torch.no_grad():
        for label in VARIANTS:
            feats,intervention=intervene(label,base['feats'],alt['feats'],dist)
            monitor.mark(label+'_raw'); start=time.monotonic()
            print('Test 61 decoding',label,intervention['changed_tokens'],'changed tokens',flush=True)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(42)
                latent=SparseTensor(torch.from_numpy(feats).to(p.device),torch.from_numpy(base['coords'].copy()).to(p.device))
                require(t3.exact(latent.feats.detach().cpu().numpy(),feats)['exact'] and t3.exact(latent.coords.detach().cpu().numpy(),base['coords'])['exact'],'Decoder input changed')
                with memory_only.final_shape_decode(): meshes,subs=p.decode_shape_slat(latent,1536)
            require(len(meshes)==1,'Expected one shape'); mesh=meshes[0]
            row=dict(stage=label+'_raw',intervention=intervention,vertices=len(mesh.vertices),faces=len(mesh.faces),views={})
            maps={}
            for view,(a,b,_,_,_) in zip(ref.config.views,trace.raster.layers(mesh.vertices,mesh.faces,t3.windows(ref.config),max_local=0),strict=True):
                metrics=t3.region_metrics(a,b,view,ref.config.thresholds); maps[view.name]=metrics
                trace.arrays(label+'-raw-'+view.name+'.npz',depth=a,second=b)
                info=dict(metrics=metrics); row['views'][view.name]=info
                if reference is not None: info['changes']=t3.compare_regions(reference[view.name],metrics,ref.config.thresholds)
                if label in ('baseline','full_guidance'):
                    ra,rb=guide.raw(label,view.name)
                    info['guide_parity']=dict(first=t3.depth_comparison(ra,a),second=t3.depth_comparison(rb,b),exact=bool(np.array_equal(ra,a) and np.array_equal(rb,b)))
                    if label=='baseline': info['source_parity']=t3.parity(a,b,ref,view)
            row['seconds']=time.monotonic()-start; trace.rows.append(row)
            if label in ('baseline','full_guidance'):
                historic=guide.stage(label+'_raw')
                if (row['vertices'],row['faces'])!=(historic['vertices'],historic['faces']) or not all(v['guide_parity']['exact'] for v in row['views'].values()):
                    raise BaselineMismatch('Saved '+label+' decoder output does not reproduce exactly')
                if label=='baseline':
                    historic=ref.stage('raw_dual_grid')
                    if (row['vertices'],row['faces'])!=(historic['vertices'],historic['faces']) or not all(v['source_parity']['exact'] for v in row['views'].values()):
                        raise BaselineMismatch('Test 2 raw baseline does not reproduce exactly')
                    reference=maps
            del latent,mesh,meshes,subs,feats
            gc.collect(); torch.cuda.empty_cache()
    return 'paired_decoder_intervention_completed'


def run(worker,event,body):
    t3 = dependencies()
    validate_request(body,t3.SCHEMA_VERSION)
    require(all(os.getenv(k)==v for k,v in FLAGS.items()), 'Test 61 endpoint flags do not match')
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
                    trace = t3.CavityTrace(directory/'cavity-test61',ref.config,dict(
                        job_id=job,attempt_id=attempt,source_job_id=JOB,source_index_sha256=INDEX_SHA,
                        request_fingerprint=fp,revision=os.getenv('SPATIALA_REVISION','unknown'),
                        source_revision=manifest['revision'],source_params=ref.params,
                        guide_job_id=GUIDE_JOB,guide_index_sha256=GUIDE_INDEX,variants=VARIANTS,cap_ancestors=CAP_ANCESTORS,
                        executed_stages='raw shape decoder only; saved latents and fixed coordinates',
                        limitations=['Oracle ancestors are manually derived from Test 4, not a production cavity detector.',
                            'Global extrapolation may be out of distribution; not a production recommendation.',
                            'No diffusion, topology repair, texture or final export; depth matches are not global topology validation.']))
                    try:
                        outcome = gpu_experiment(engine,ref,guide,trace,monitor)
                    except BaselineMismatch as error:
                        outcome = 'blocked_baseline'
                        trace.rows.append(dict(stage='baseline_gate',skipped=str(error)))
                    require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                trace.identity['outcome'] = outcome
                report = trace.finish(STAGES)
                require(report['complete']==(outcome=='paired_decoder_intervention_completed'),'Unexpected completion state')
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
