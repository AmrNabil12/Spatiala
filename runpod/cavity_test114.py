"""Frozen image-assisted support proposals, diagnostic only (approximate known-camera registration).
No reference cavity masks or floor depth used to construct candidate cells. No production authorization.
"""
from __future__ import annotations
import base64
import gc
import hashlib
import os
import time
import zlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
if __package__:
    from . import cavity_test107 as thin
else:
    import cavity_test107 as thin
previous=thin.previous
prior=thin.prior
old=thin.old
require=thin.require
sha=thin.sha
asha=thin.asha
BUDGET=thin.BUDGET
MODE='cavity-image-assisted-support-test114'
FLAGS=dict(thin.FLAGS,SPATIALA_CAVITY_TEST107='0',SPATIALA_CAVITY_TEST114='1')
SOURCE_JOB=thin.SOURCE_JOB
SOURCE_ATTEMPT=thin.SOURCE_ATTEMPT
SOURCE_INDEX=thin.SOURCE_INDEX
SOURCE_PREFIX=thin.SOURCE_PREFIX
INPUT_SHA=thin.INPUT_SHA
REQUIRED=thin.REQUIRED
BASE_PARAMS=thin.BASE_PARAMS
canonical_params=previous.canonical_params
N=previous.N
VARIANTS=('baseline','image65','image70')
load_source=thin.load_source
NEW_SEED=11443
ADD_META={'image65': {'fraction': 0.65, 'added_tokens': 1176, 'add_sha256': '9db93ed0e287894500130d283c2541add89b1c34c9f7beb8089f76a478a1e948', 'tokens': 22323, 'coord_sha256': 'dc0347f3e0579cea4dcae3ee301501ad7035de95a3433f923f390fb52ae2dd07', 'noise_sha256': 'fb8d50a87ba2c8101572be2398db8590b0bbe2b8c7e962fc33e8ea27feb6bf58', 'reused_thick_added_noise': 583, 'new_coordinate_noise': 593}, 'image70': {'fraction': 0.7, 'added_tokens': 1176, 'add_sha256': 'e15913917b306251d85adb9d8794c3509f942f70a3c126a68887378b0baf67b5', 'tokens': 22323, 'coord_sha256': '9c4f8a859a341b4c62cac19eb3b553e7a0052520b5a8d2d7a30c0031fa9614e2', 'noise_sha256': 'd0e024021ae8baec144536043b20a1c08ecba6804faac23cf19eef2cab3de8c9', 'reused_thick_added_noise': 1166, 'new_coordinate_noise': 10}}
ADD_B64={'image65': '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', 'image70': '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'}
SPEC=dict(resolution=1536,seed=42,base_tokens=N,variants=list(VARIANTS),base_sampler=BASE_PARAMS,
          support='geometry-only enclosed gap and inferred underside; image-ranked depth hypotheses with approximate calibrated pose',
          selection='fixed prior CPU proposals, no reference cavity mask or floor depth; diagnostic only',
          proposals=ADD_META,new_noise_seed=NEW_SEED,new_noise_algorithm='coordinate-seeded PCG64 float32; preserve baseline and reuse Test102 overlapping new-cell noise',
          source_test102_index=SOURCE_INDEX,baseline_index=previous.SOURCE_INDEX,
          raw_only=True,space='upstream',budget_bytes=BUDGET,baseline_exact_required=True)

def identity():
    return prior.dependencies().fingerprint(INPUT_SHA,dict(diagnostic=MODE,source_job_id=SOURCE_JOB,source_index_sha256=SOURCE_INDEX,spec=SPEC))

def validate_request(body,schema):
    require(isinstance(body,dict) and set(body)=={'schema_version','diagnostic','client_job_id','source_job_id','source_index_sha256'} and type(body['schema_version']) is int and body['schema_version']==schema and body['diagnostic']==MODE and body['source_job_id']==SOURCE_JOB and body['source_index_sha256']==SOURCE_INDEX and body['client_job_id'] not in (SOURCE_JOB,previous.SOURCE_JOB),'Invalid Test 114 request')

def additions(label):
    require(label in ADD_META,'Unexpected proposal')
    m=ADD_META[label];raw=zlib.decompress(base64.b64decode(ADD_B64[label]))
    require(len(raw)==m['added_tokens']*3,'Proposal byte count mismatch')
    a=np.c_[np.zeros(m['added_tokens'],np.int32),np.frombuffer(raw,np.uint8).reshape(-1,3).astype(np.int32)]
    require(previous.coords_ok(a,m['added_tokens']) and asha(a)==m['add_sha256'],'Proposal coordinates mismatch')
    return a

def make_inputs(base,thick_coords,thick_noise,a):
    c=base['coords'];n=base['noise'];require(previous.coords_ok(c,len(c)) and n.shape==(len(c),32) and n.dtype.str=='<f4' and np.isfinite(n).all(),'Invalid baseline noise')
    require(previous.coords_ok(a,len(a)) and previous.coords_ok(thick_coords,len(thick_coords)) and thick_noise.shape==(len(thick_coords),32) and thick_noise.dtype.str=='<f4' and np.isfinite(thick_noise).all(),'Invalid proposal or reference noise')
    require(0<len(a)<=.25*len(c) and len(c)+len(a)<=65536,'Proposal exceeds bounded edit fraction')
    q=np.concatenate([c,a]);order=np.lexsort((q[:,3],q[:,2],q[:,1],q[:,0]));q=np.ascontiguousarray(q[order]);require(previous.coords_ok(q,len(c)+len(a)),'Proposal duplicates existing coordinates')
    mapping={tuple(k):v for k,v in zip(thick_coords,thick_noise)}
    require(all(tuple(k) in mapping and np.array_equal(mapping[tuple(k)],v) for k,v in zip(c,n)),'Original noise differs in reference')
    extra=np.empty((len(a),32),np.float32);reused=0
    for i,k in enumerate(a):
        key=tuple(k)
        if key in mapping:extra[i]=mapping[key];reused+=1
        else:extra[i]=np.random.Generator(np.random.PCG64(np.random.SeedSequence([NEW_SEED,*map(int,k[1:])]))).standard_normal(32,dtype=np.float32)
    noise=np.ascontiguousarray(np.concatenate([n,extra])[order]);require(np.array_equal(noise[np.argsort(order)[:len(c)]],n),'Baseline noise changed')
    return q,noise,reused

def inputs(ref,label):
    require(label in VARIANTS,'Unexpected variant');b=ref['base']
    if label=='baseline':return b['coords'].copy(),b['noise'].copy()
    m=ADD_META[label];q,n,reused=make_inputs(b,ref['thick_coords'],ref['thick_noise'],additions(label))
    require(len(q)==m['tokens'] and asha(q)==m['coord_sha256'] and asha(n)==m['noise_sha256'] and reused==m['reused_thick_added_noise'],'Proposal input mismatch')
    return q,n

def verify_inputs(ref):
    for label in VARIANTS:inputs(ref,label)

def capture(trace,label,v,f):
    require(label in VARIANTS[1:],'Unexpected capture label');layout={}
    for k,a,dtype in [('vertices',v,'<f4'),('faces',f,'<i4')]:
        require(len(a.shape)==2 and a.shape[1]==3 and 0<len(a)<=100_000_000,'Invalid raw mesh size');h=hashlib.sha256();chunks=[]
        for i in range(0,len(a),prior.CHUNK_ROWS):
            b=a[i:i+prior.CHUNK_ROWS];b=old.host(b) if hasattr(b,'detach') else np.ascontiguousarray(b)
            require(b.dtype.str==dtype and b.shape==(min(prior.CHUNK_ROWS,len(a)-i),3),'Unexpected mesh chunk')
            require(np.isfinite(b).all() if k=='vertices' else b.min()>=0 and b.max()<len(v),'Invalid mesh data');h.update(memoryview(b).cast('B'));name=f'{label}-{k}-{len(chunks):03d}.npz';trace.arrays(name,data=b);chunks.append(dict(name=name,start=i,rows=len(b)))
        layout[k]=dict(shape=[len(a),3],dtype=dtype,sha256=h.hexdigest(),chunks=chunks)
    return layout

def gpu_experiment(engine,ref,trace,monitor):
    import torch
    import memory_only
    from trellis2.modules.sparse import SparseTensor
    from trellis2.modules.attention import config as dense
    from trellis2.modules.sparse import config as sparse
    t3=prior.dependencies();p=engine._pipeline;base=ref['base'];r=base['report'];runtime=t3.runtime_provenance()
    hub=Path(os.environ.get('HF_HOME','/runpod-volume/hf_cache'))/'hub';cached={k:(hub/k/'refs/main').read_text().strip() for k in r['cached_revisions'] if (hub/k/'refs/main').is_file()}
    require(all(runtime.get(k)==r['runtime'].get(k) for k in ('packages','sources')) and cached==r['cached_revisions'] and engine.model_id==r['model_id'],'Historical runtime differs')
    require(engine.low_vram and p.low_vram and dense.BACKEND=='flash_attn' and sparse.ATTN=='flash_attn' and torch.get_default_dtype()==torch.float32 and canonical_params(p.shape_slat_sampler_params)==BASE_PARAMS and type(p.shape_slat_sampler).__name__=='FlowEulerGuidanceIntervalSampler','Unexpected sampler context')
    model=p.models['shape_slat_flow_model_1024'];require(model.in_channels==32,'Unexpected high-flow channels');rows=[];baseline_exact=False
    with torch.no_grad():
        for label in VARIANTS:
            c,n=inputs(ref,label);overrides={};expected=dict(BASE_PARAMS,**overrides);seen=[];original=p.shape_slat_sampler.sample;start=time.monotonic()
            def observed(flow,noise,*args,**kwargs):
                require(flow is model and not seen and not args and np.array_equal(old.host(noise.coords),c),'Unexpected high sampler invocation')
                require(canonical_params({k:kwargs[k] for k in BASE_PARAMS})==expected,'Unexpected sampler parameters')
                for k,v in base['cond'].items():require(np.array_equal(old.host(kwargs[k]),v),'Conditioning changed '+k)
                fixed=SparseTensor(torch.from_numpy(n.copy()).to(p.device),torch.from_numpy(c.copy()).to(p.device));require(np.array_equal(old.host(fixed.feats),n) and np.array_equal(old.host(fixed.coords),c),'Fixed noise transfer mismatch');seen.append(True)
                return original(flow,fixed,**kwargs)
            monitor.mark(label+'_sample');print('Test 114',label,'high-shape sample',len(c),'tokens',flush=True)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]),patch.object(p.shape_slat_sampler,'sample',observed):
                torch.manual_seed(42);cond={k:torch.from_numpy(v.copy()).to(p.device) for k,v in base['cond'].items()};lat=p.sample_shape_slat(cond,model,torch.from_numpy(c.copy()).to(p.device),sampler_params=overrides)
            fc=old.host(lat.coords);ff=old.host(lat.feats);require(len(seen)==1 and np.array_equal(fc,c) and ff.shape==(len(c),32) and ff.dtype.str=='<f4' and np.isfinite(ff).all(),'Invalid high latent')
            exact=bool(np.array_equal(ff,base['feats'])) if label=='baseline' else None
            row=dict(variant=label,tokens=len(c),params=expected,coord_sha256=asha(c),noise_sha256=asha(n),latent_sha256=asha(ff),latent_exact=exact,sample_seconds=time.monotonic()-start)
            trace.arrays(label+'-high.npz',coords=fc,feats=ff)
            if label=='baseline':require(exact,'Historical high-shape latent replay mismatch; no alternatives executed')
            else:trace.arrays(label+'-noise.npz',coords=c,noise=n)
            del lat,cond;gc.collect();torch.cuda.empty_cache();monitor.mark(label+'_raw');start=time.monotonic()
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(42);z=SparseTensor(torch.from_numpy(ff.copy()).to(p.device),torch.from_numpy(c.copy()).to(p.device))
                with memory_only.final_shape_decode():meshes,subs=p.decode_shape_slat(z,1536)
            require(len(meshes)==1,'Expected single raw mesh');m=meshes[0]
            if label=='baseline':
                for k,value in [('vertices',m.vertices),('faces',m.faces)]:
                    spec=r['raw_mesh'][k];require(list(value.shape)==spec['shape'] and old.host(value[:1]).dtype.str==spec['dtype'] and old.native_hash(value)==spec['sha256'],'Historical raw mesh replay mismatch '+k)
                baseline_exact=True;row['raw_replay_exact']=True;row['raw_mesh']=r['raw_mesh']
            else:
                require(baseline_exact,'Baseline replay gate not passed');row['raw_mesh']=capture(trace,label,m.vertices,m.faces)
            row['decode_capture_seconds']=time.monotonic()-start;rows.append(row);del z,m,meshes,subs;gc.collect();torch.cuda.empty_cache()
        require(baseline_exact,'Missing exact replay')
    return dict(baseline_exact=True,decoded_resolution=1536,variants=rows,runtime=runtime,cached_revisions=cached)

def run(worker,event,body):
    t3=prior.dependencies();validate_request(body,t3.SCHEMA_VERSION);require(all(os.getenv(k)==v for k,v in FLAGS.items()),'Test 114 endpoint flags mismatch')
    job=t3.identifier(body['client_job_id']);fp=identity()
    with worker.lock:
        store=worker.store or t3.ArtifactStore(quota_bytes=int(os.environ['SPATIALA_VOLUME_QUOTA_BYTES']));root=store.job(job);dest=root/'diagnostic-manifest.json'
        if dest.exists():
            m=t3.read(dest);require(m['request_fingerprint']==fp and m['diagnostic']==MODE,'Existing diagnostic differs');return m
        m=t3.read(store.job(SOURCE_JOB)/'diagnostic-manifest.json');bm=t3.read(store.job(previous.SOURCE_JOB)/'diagnostic-manifest.json');ref=load_source(store.root/SOURCE_PREFIX,m,store.root/previous.SOURCE_PREFIX,bm);verify_inputs(ref);store.headroom(minimum=2*1024**3+BUDGET)
        with store.claim(job,fp,event.get('id')) as (attempt,directory):
            started=time.monotonic();trace=None
            common=dict(job_id=job,attempt_id=attempt,input_sha256=INPUT_SHA,request_fingerprint=fp,diagnostic=MODE,revision=os.getenv('SPATIALA_REVISION','unknown'),source_job_id=SOURCE_JOB,source_index_sha256=SOURCE_INDEX,spec=SPEC)
            try:
                import torch
                policy=t3.validate_cuda(torch,'1536_cascade');require('6000 ada' in policy['name'].lower(),'RTX 6000 Ada required');monitor=t3.DeviceMemory(directory/'device-memory.json',torch.cuda,budget_bytes=policy['budget_bytes'])
                with monitor:
                    monitor.mark('loading_weights')
                    if worker.engine is None:worker.engine=t3.Trellis2Engine()
                    engine=worker.engine
                    if engine.status!='ready':engine._load_worker()
                    require(engine.status=='ready','Model initialization failed: '+str(engine.error));trace=old.Evidence(directory/'cavity-test114');evidence=gpu_experiment(engine,ref,trace,monitor);require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                require(monitor.report['observed_within_budget'],'Observed GPU memory exceeds budget')
                common.update(complete=True,outcome='image_assisted_support_completed');index_sha=trace.finish(dict(common,**evidence));store.headroom();result=dict(common,schema_version=t3.SCHEMA_VERSION,status='diagnostic_completed',profile_prefix=trace.directory.relative_to(store.root).as_posix()+'/',index_sha256=index_sha,seconds=time.monotonic()-started,device_memory=monitor.report);t3.publish_json(dest,result);return result
            except Exception as error:
                if worker.engine is not None:
                    try:worker.engine._release_vram(offload_models=True)
                    except Exception:pass
                    worker.engine=None
                if trace is not None and not (trace.directory/'report.json').exists():
                    try:trace.finish(dict(common,complete=False,outcome='failed',error=str(error)[:2000]))
                    except Exception:pass
                t3.publish_json(root/'status.json',dict(status='FAILED',job_id=job,attempt_id=attempt,request_fingerprint=fp,error=str(error)[:2000]));raise
