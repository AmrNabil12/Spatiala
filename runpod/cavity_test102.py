"""Diagnostic-only high-shape support addition, frozen slot oracle; never a production repair."""
from __future__ import annotations
import base64
import gc
import hashlib
import io
import json
import os
import time
import zipfile
import zlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
if __package__:
    from . import cavity_test87 as old
else:
    import cavity_test87 as old
prior=old.prior
require=old.require
MODE='cavity-high-shape-support-test102'
FLAGS=dict(old.FLAGS,SPATIALA_CAVITY_TEST87='0',SPATIALA_CAVITY_TEST102='1')
SOURCE_JOB='88d8b90d24b945e8bb7bfbd58731dcd5'
SOURCE_ATTEMPT='b8695e892f5c4997be0ca72b95813c1b'
SOURCE_INDEX='81416ab8a057741968ffecd2999aa03125330ae6ac288b33c3caff73f02344e8'
SOURCE_REVISION='872041639bda3f728857428582eb2b645f93d972'
SOURCE_FINGERPRINT='169ee1fb0bd6c9c7c678c8045781da58bba2bb2e71ac7ab29ecef2640e377342'
INPUT_SHA='dc85e5ab04d910283b1968c6344c1fe039c48dffd080c216fae87a73e7e10fb6'
SOURCE_PREFIX=f'queue-jobs/{SOURCE_JOB}/attempts/{SOURCE_ATTEMPT}/cavity-test87/'
BASE_PARAMS=dict(steps=12,guidance_strength=7.5,guidance_rescale=.5,guidance_interval=[.6,1.],rescale_t=3.)
N=21147
ADD_N=4486
ADD_SHA='aed03ce98d6e38323062b014d5a20f4d97f4c85b904b86e015381fe4e1319535'
# Fixed evaluation-only floor/backing oracle from Tests 97-101. int8 XYZ, batch=0.
ADD_B64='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'
VARIANTS=('baseline','full_guidance','support_added')
BUDGET=old.BUDGET
SPEC=dict(resolution=1536,seed=42,base_tokens=N,added_tokens=ADD_N,add_sha256=ADD_SHA,new_noise_seed=43,
          new_noise_algorithm='numpy-PCG64-float32',variants=list(VARIANTS),base_sampler=BASE_PARAMS,
          support='frozen floor and backing oracle, one-cell dilation',budget_bytes=BUDGET,
          raw_only=True,space='upstream',baseline_exact_required=True)
REQUIRED=('report.json','cond-1024.npz','high-noise.npz','high-latent.npz','high-initial-coords.npz')

def sha(a):return hashlib.sha256(a).hexdigest()
def asha(a):return sha(np.ascontiguousarray(a).tobytes())
def identity():return prior.dependencies().fingerprint(INPUT_SHA,dict(diagnostic=MODE,source_job_id=SOURCE_JOB,source_index_sha256=SOURCE_INDEX,spec=SPEC))
def validate_request(body,schema):
    require(isinstance(body,dict) and set(body)=={'schema_version','diagnostic','client_job_id','source_job_id','source_index_sha256'} and type(body['schema_version']) is int and body['schema_version']==schema and body['diagnostic']==MODE and body['source_job_id']==SOURCE_JOB and body['source_index_sha256']==SOURCE_INDEX and body['client_job_id']!=SOURCE_JOB,'Invalid Test 102 request')
def validate_source_manifest(m):
    require(isinstance(m,dict) and m.get('status')=='diagnostic_completed' and m.get('complete') is True and m.get('diagnostic')==old.MODE and m.get('outcome')=='baseline_capture_completed' and m.get('spec')==old.SPEC and m.get('job_id')==SOURCE_JOB and m.get('attempt_id')==SOURCE_ATTEMPT and m.get('revision')==SOURCE_REVISION and m.get('request_fingerprint')==SOURCE_FINGERPRINT and m.get('index_sha256')==SOURCE_INDEX and m.get('input_sha256')==INPUT_SHA and m.get('profile_prefix')==SOURCE_PREFIX and m.get('device_memory',{}).get('observed_within_budget') is True,'Historical slot manifest mismatch')
    return m

def canonical_params(p):
    p=dict(p);p['guidance_interval']=list(p['guidance_interval']);return p

def coords_ok(c,n):
    return c.dtype.str=='<i4' and c.shape==(n,4) and (c[:,0]==0).all() and (c[:,1:]>=0).all() and (c[:,1:]<96).all() and np.array_equal(c,np.unique(c,axis=0))

def load_source(folder,manifest):
    m=validate_source_manifest(manifest);folder=Path(folder).resolve()
    ip=(folder/'index.json').resolve();require(ip.is_relative_to(folder) and ip.stat().st_size<=1024**2,'Invalid source index')
    data=ip.read_bytes();require(sha(data)==SOURCE_INDEX,'Historical source index mismatch');idx=prior.check_index(json.loads(data))
    def checked(name):
        p=(folder/name).resolve();require(name in idx and p.is_relative_to(folder) and p.stat().st_size==idx[name]['bytes'],'Invalid historical artifact '+name)
        b=p.read_bytes();require(sha(b)==idx[name]['sha256'],'Source artifact checksum mismatch '+name);return b
    r=json.loads(checked('report.json'))
    for k in ('job_id','attempt_id','revision','request_fingerprint','diagnostic','input_sha256','complete','outcome','spec'):require(r[k]==m[k],'Historical report mismatch '+k)
    require(r['decoded_resolution']==1536 and r['high_tokens']==N and r['raw_replay_exact'] is True and canonical_params(r['shape_sampler_params'])==BASE_PARAMS,'Invalid historical baseline')
    def arrays(name,shapes):
        b=checked(name)
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            require(set(z.namelist())=={k+'.npy' for k in shapes} and len(z.namelist())==len(shapes),'Unexpected NPZ members')
            for k,(shape,dtype) in shapes.items():require(z.getinfo(k+'.npy').file_size<=int(np.prod(shape))*np.dtype(dtype).itemsize+1024,'Oversized NPZ member')
        with np.load(io.BytesIO(b),allow_pickle=False) as z:out={k:z[k] for k in shapes}
        for k,(shape,dtype) in shapes.items():require(out[k].shape==shape and out[k].dtype.str==dtype and np.isfinite(out[k]).all(),'Invalid array '+k)
        return out
    c=((N,4),'<i4');f=((N,32),'<f4');condshape=((1,4101,1024),'<f4')
    noise=arrays('high-noise.npz',dict(coords=c,noise=f));latent=arrays('high-latent.npz',dict(coords=c,feats=f));initial=arrays('high-initial-coords.npz',dict(coords=c));cond=arrays('cond-1024.npz',dict(cond=condshape,neg_cond=condshape))
    require(coords_ok(noise['coords'],N) and np.array_equal(noise['coords'],latent['coords']) and np.array_equal(noise['coords'],initial['coords']),'Historical coordinates differ')
    require(asha(noise['coords'])==r['sampler_calls'][-1]['coords_sha256'],'Historical high coordinate hash mismatch')
    return dict(report=r,coords=noise['coords'],noise=noise['noise'],feats=latent['feats'],cond=cond,index=idx)

def additions():
    raw=zlib.decompress(base64.b64decode(ADD_B64));require(len(raw)==ADD_N*3,'Oracle byte count mismatch')
    a=np.c_[np.zeros(ADD_N,np.int32),np.frombuffer(raw,np.uint8).reshape(ADD_N,3).astype(np.int32)]
    require(coords_ok(a,ADD_N) and asha(a)==ADD_SHA,'Oracle coordinates mismatch');return a

def inputs(ref,variant):
    require(variant in VARIANTS,'Unexpected variant');c=ref['coords'];n=ref['noise']
    if variant!='support_added':return c.copy(),n.copy()
    a=additions();joined=np.concatenate([c,a]);order=np.lexsort((joined[:,3],joined[:,2],joined[:,1],joined[:,0]));q=joined[order]
    require(coords_ok(q,N+ADD_N) and len(q)<=65536 and ADD_N/N<=.25,'Support bound or duplicate coordinate failed')
    # All preexisting coordinate-wise noise is retained byte-for-byte; only new cells receive fresh seeded noise.
    extra=np.random.Generator(np.random.PCG64(43)).standard_normal((ADD_N,32),dtype=np.float32)
    noise=np.concatenate([n,extra])[order]
    require(np.array_equal(noise[np.argsort(order)[:N]],n),'Original coordinate noise changed')
    return np.ascontiguousarray(q),np.ascontiguousarray(noise)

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
    t3=prior.dependencies();p=engine._pipeline;r=ref['report'];runtime=t3.runtime_provenance()
    hub=Path(os.environ.get('HF_HOME','/runpod-volume/hf_cache'))/'hub';cached={k:(hub/k/'refs/main').read_text().strip() for k in r['cached_revisions'] if (hub/k/'refs/main').is_file()}
    require(all(runtime.get(k)==r['runtime'].get(k) for k in ('packages','sources')) and cached==r['cached_revisions'] and engine.model_id==r['model_id'],'Historical runtime differs')
    require(engine.low_vram and p.low_vram and dense.BACKEND=='flash_attn' and sparse.ATTN=='flash_attn' and torch.get_default_dtype()==torch.float32 and canonical_params(p.shape_slat_sampler_params)==BASE_PARAMS and type(p.shape_slat_sampler).__name__=='FlowEulerGuidanceIntervalSampler','Unexpected sampler context')
    model=p.models['shape_slat_flow_model_1024'];require(model.in_channels==32,'Unexpected high-flow channels');rows=[];baseline_exact=False
    with torch.no_grad():
        for label in VARIANTS:
            c,n=inputs(ref,label);overrides={'guidance_interval':[0.,1.]} if label=='full_guidance' else {};expected=dict(BASE_PARAMS,**overrides);seen=[];original=p.shape_slat_sampler.sample;start=time.monotonic()
            def observed(flow,noise,*args,**kwargs):
                require(flow is model and not seen and not args and np.array_equal(old.host(noise.coords),c),'Unexpected high sampler invocation')
                require(canonical_params({k:kwargs[k] for k in BASE_PARAMS})==expected,'Unexpected sampler parameters')
                for k,v in ref['cond'].items():require(np.array_equal(old.host(kwargs[k]),v),'Conditioning changed '+k)
                fixed=SparseTensor(torch.from_numpy(n.copy()).to(p.device),torch.from_numpy(c.copy()).to(p.device));require(np.array_equal(old.host(fixed.feats),n) and np.array_equal(old.host(fixed.coords),c),'Fixed noise transfer mismatch');seen.append(True)
                return original(flow,fixed,**kwargs)
            monitor.mark(label+'_sample');print('Test 102',label,'high-shape sample',len(c),'tokens',flush=True)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]),patch.object(p.shape_slat_sampler,'sample',observed):
                torch.manual_seed(42);cond={k:torch.from_numpy(v.copy()).to(p.device) for k,v in ref['cond'].items()};lat=p.sample_shape_slat(cond,model,torch.from_numpy(c.copy()).to(p.device),sampler_params=overrides)
            fc=old.host(lat.coords);ff=old.host(lat.feats);require(len(seen)==1 and np.array_equal(fc,c) and ff.shape==(len(c),32) and ff.dtype.str=='<f4' and np.isfinite(ff).all(),'Invalid high latent')
            exact=bool(np.array_equal(ff,ref['feats'])) if label=='baseline' else None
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
    t3=prior.dependencies();validate_request(body,t3.SCHEMA_VERSION);require(all(os.getenv(k)==v for k,v in FLAGS.items()),'Test 102 endpoint flags mismatch')
    job=t3.identifier(body['client_job_id']);fp=identity()
    with worker.lock:
        store=worker.store or t3.ArtifactStore(quota_bytes=int(os.environ['SPATIALA_VOLUME_QUOTA_BYTES']));root=store.job(job);dest=root/'diagnostic-manifest.json'
        if dest.exists():
            m=t3.read(dest);require(m['request_fingerprint']==fp and m['diagnostic']==MODE,'Existing diagnostic differs');return m
        m=t3.read(store.job(SOURCE_JOB)/'diagnostic-manifest.json');ref=load_source(store.root/SOURCE_PREFIX,m);inputs(ref,'support_added');store.headroom(minimum=2*1024**3+BUDGET)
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
                    require(engine.status=='ready','Model initialization failed: '+str(engine.error));trace=old.Evidence(directory/'cavity-test102');evidence=gpu_experiment(engine,ref,trace,monitor);require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                require(monitor.report['observed_within_budget'],'Observed GPU memory exceeds budget')
                common.update(complete=True,outcome='support_intervention_completed');index_sha=trace.finish(dict(common,**evidence));store.headroom();result=dict(common,schema_version=t3.SCHEMA_VERSION,status='diagnostic_completed',profile_prefix=trace.directory.relative_to(store.root).as_posix()+'/',index_sha256=index_sha,seconds=time.monotonic()-started,device_memory=monitor.report);t3.publish_json(dest,result);return result
            except Exception as error:
                if worker.engine is not None:
                    try:worker.engine._release_vram(offload_models=True)
                    except Exception:pass
                    worker.engine=None
                if trace is not None and not (trace.directory/'report.json').exists():
                    try:trace.finish(dict(common,complete=False,outcome='failed',error=str(error)[:2000]))
                    except Exception:pass
                t3.publish_json(root/'status.json',dict(status='FAILED',job_id=job,attempt_id=attempt,request_fingerprint=fp,error=str(error)[:2000]));raise
