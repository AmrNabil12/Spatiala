"""Pinned thin-support ablation. Diagnostic only: use a known reference surface oracle."""
from __future__ import annotations
import gc
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
if __package__:
    from . import cavity_test102 as previous
else:
    import cavity_test102 as previous
old=previous.old
prior=previous.prior
require=previous.require
sha=previous.sha
asha=previous.asha
BUDGET=previous.BUDGET
MODE='cavity-thin-support-test107'
FLAGS=dict(previous.FLAGS,SPATIALA_CAVITY_TEST102='0',SPATIALA_CAVITY_TEST107='1')
SOURCE_JOB='0fa53fc1330e412c92d5dabd1509b96c'
SOURCE_ATTEMPT='78b742d3f81e44fa842a7132ed7593fa'
SOURCE_INDEX='f5abc13676acc04029455ff83437be307d259752dac9fef596252a227aa7dbc1'
SOURCE_REVISION='75fe1ffa1bfb6f95867cbb204a54ad4a027d5691'
SOURCE_FINGERPRINT='331014e38265f1ca9e3c70ca9c56f01566f3d6b4428da1016a7f6ff15708959d'
SOURCE_PREFIX=f'queue-jobs/{SOURCE_JOB}/attempts/{SOURCE_ATTEMPT}/cavity-test102/'
INPUT_SHA=previous.INPUT_SHA
REQUIRED=('report.json','baseline-high.npz','support_added-high.npz','support_added-noise.npz')
LAYERS=(34,42)
THIN_N=22483
THIN_SHA='38aa6a5baf65d2cf7e65c7108943c2de33ab7c0a7e5dcc8b1bebdf1996da3ae8'
VARIANTS=('thick_replay','center_decode','center_resample')
BASE_PARAMS=previous.BASE_PARAMS
SPEC=dict(resolution=1536,seed=42,source_test102_index=SOURCE_INDEX,baseline_job=previous.SOURCE_JOB,baseline_index=previous.SOURCE_INDEX,
          kept_added_z_layers=list(LAYERS),thin_tokens=THIN_N,thin_coord_sha256=THIN_SHA,variants=list(VARIANTS),base_sampler=BASE_PARAMS,
          preserve_all_original_coords=True,noise_subset_of_test102=True,raw_only=True,space='upstream',budget_bytes=BUDGET)

def identity():
    return prior.dependencies().fingerprint(INPUT_SHA,dict(diagnostic=MODE,source_job_id=SOURCE_JOB,source_index_sha256=SOURCE_INDEX,spec=SPEC))

def validate_request(body,schema):
    require(isinstance(body,dict) and set(body)=={'schema_version','diagnostic','client_job_id','source_job_id','source_index_sha256'} and type(body['schema_version']) is int and body['schema_version']==schema and body['diagnostic']==MODE and body['source_job_id']==SOURCE_JOB and body['source_index_sha256']==SOURCE_INDEX and body['client_job_id'] not in (SOURCE_JOB,previous.SOURCE_JOB),'Invalid Test 107 request')

def validate_source_manifest(m):
    require(isinstance(m,dict) and m.get('status')=='diagnostic_completed' and m.get('complete') is True and m.get('outcome')=='support_intervention_completed' and m.get('diagnostic')==previous.MODE and m.get('spec')==previous.SPEC and m.get('job_id')==SOURCE_JOB and m.get('attempt_id')==SOURCE_ATTEMPT and m.get('index_sha256')==SOURCE_INDEX and m.get('revision')==SOURCE_REVISION and m.get('request_fingerprint')==SOURCE_FINGERPRINT and m.get('profile_prefix')==SOURCE_PREFIX and m.get('input_sha256')==INPUT_SHA and m.get('source_job_id')==previous.SOURCE_JOB and m.get('source_index_sha256')==previous.SOURCE_INDEX and m.get('device_memory',{}).get('observed_within_budget') is True,'Historical Test 102 manifest mismatch')
    return m

def thin_inputs(ref):
    c=ref['thick_coords'];n=ref['thick_noise'];f=ref['thick_feats'];base=ref['base']['coords'];key=lambda a:np.ravel_multi_index(a[:,1:].T,(96,96,96))
    require(previous.coords_ok(c,previous.N+previous.ADD_N) and previous.coords_ok(base,previous.N),'Invalid thick or original coordinates')
    require(n.dtype.str==f.dtype.str=='<f4' and n.shape==f.shape==(len(c),32) and np.isfinite(n).all() and np.isfinite(f).all(),'Invalid thick feature/noise arrays')
    k=key(c);b=key(base);loc=np.searchsorted(k,b);require((loc<len(c)).all() and np.array_equal(c[loc],base),'Original coordinates missing from thick support')
    require(np.array_equal(n[loc],ref['base']['noise']),'Original coordinate noise mismatch')
    new=~np.isin(k,b);require(np.array_equal(c[new],previous.additions()),'Thick oracle coordinates mismatch')
    keep=~new|np.isin(c[:,3],LAYERS);q=np.ascontiguousarray(c[keep]);noise=np.ascontiguousarray(n[keep]);feats=np.ascontiguousarray(f[keep])
    require(previous.coords_ok(q,THIN_N) and asha(q)==THIN_SHA and THIN_N<previous.N+previous.ADD_N,'Unexpected thin support')
    return q,noise,feats

def load_source(folder,manifest,baseline_folder,baseline_manifest):
    m=validate_source_manifest(manifest);base=previous.load_source(baseline_folder,baseline_manifest);folder=Path(folder).resolve()
    ip=(folder/'index.json').resolve();require(ip.is_relative_to(folder) and ip.stat().st_size<=1024**2,'Invalid Test 102 index');raw=ip.read_bytes();require(sha(raw)==SOURCE_INDEX,'Test 102 index checksum mismatch');idx=prior.check_index(json.loads(raw))
    def checked(name):
        p=(folder/name).resolve();require(name in idx and p.is_relative_to(folder) and p.stat().st_size==idx[name]['bytes'],'Missing or invalid Test 102 artifact '+name);raw=p.read_bytes();require(sha(raw)==idx[name]['sha256'],'Test 102 artifact checksum mismatch '+name);return raw
    r=json.loads(checked('report.json'))
    for k in ('job_id','attempt_id','revision','request_fingerprint','diagnostic','input_sha256','source_job_id','source_index_sha256','spec','complete','outcome'):require(r[k]==m[k],'Test 102 report mismatch '+k)
    require(r['baseline_exact'] is True and r['decoded_resolution']==1536 and [v['variant'] for v in r['variants']]==list(previous.VARIANTS),'Invalid Test 102 replay')
    require(r['runtime']['packages']==base['report']['runtime']['packages'] and r['runtime']['sources']==base['report']['runtime']['sources'] and r['cached_revisions']==base['report']['cached_revisions'],'Historical runtime mismatch')
    row=r['variants'][-1];brow=r['variants'][0];require(brow['raw_replay_exact'] is True and brow['latent_exact'] is True and brow['raw_mesh']==base['report']['raw_mesh'],'Original replay mismatch')
    def arrays(name,n,feature):
        b=checked(name);spec={'coords':((n,4),'<i4'),feature:((n,32),'<f4')}
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            require(set(z.namelist())=={k+'.npy' for k in spec} and len(z.namelist())==len(spec),'Unexpected NPZ members')
            for k,(shape,dt) in spec.items():require(z.getinfo(k+'.npy').file_size<=int(np.prod(shape))*np.dtype(dt).itemsize+1024,'Oversized NPZ member')
        with np.load(io.BytesIO(b),allow_pickle=False) as z:out={k:z[k] for k in spec}
        for k,(shape,dt) in spec.items():require(out[k].shape==shape and out[k].dtype.str==dt and np.isfinite(out[k]).all(),'Invalid Test 102 array '+k)
        return out
    b=arrays('baseline-high.npz',previous.N,'feats');require(np.array_equal(b['coords'],base['coords']) and np.array_equal(b['feats'],base['feats']) and asha(b['feats'])==brow['latent_sha256'],'Test 102 baseline latent differs')
    n=previous.N+previous.ADD_N;f=arrays('support_added-high.npz',n,'feats');noise=arrays('support_added-noise.npz',n,'noise');require(np.array_equal(f['coords'],noise['coords']) and asha(f['coords'])==row['coord_sha256'] and asha(f['feats'])==row['latent_sha256'] and asha(noise['noise'])==row['noise_sha256'] and row['tokens']==n and row['params']==BASE_PARAMS,'Thick intervention arrays mismatch')
    ref=dict(base=base,report=r,index=idx,thick_coords=f['coords'],thick_feats=f['feats'],thick_noise=noise['noise']);thin_inputs(ref);return ref

def capture(trace,label,v,f):
    require(label in VARIANTS[1:],'Unexpected capture label');layout={}
    for k,a,dtype in [('vertices',v,'<f4'),('faces',f,'<i4')]:
        require(len(a.shape)==2 and a.shape[1]==3 and 0<len(a)<=100_000_000,'Invalid raw mesh size');h=hashlib.sha256();chunks=[]
        for i in range(0,len(a),prior.CHUNK_ROWS):
            b=a[i:i+prior.CHUNK_ROWS];b=old.host(b) if hasattr(b,'detach') else np.ascontiguousarray(b)
            require(b.dtype.str==dtype and b.shape==(min(prior.CHUNK_ROWS,len(a)-i),3),'Unexpected mesh chunk');require(np.isfinite(b).all() if k=='vertices' else b.min()>=0 and b.max()<len(v),'Invalid mesh data');h.update(memoryview(b).cast('B'));name=f'{label}-{k}-{len(chunks):03d}.npz';trace.arrays(name,data=b);chunks.append(dict(name=name,start=i,rows=len(b)))
        layout[k]=dict(shape=[len(a),3],dtype=dtype,sha256=h.hexdigest(),chunks=chunks)
    return layout

def gpu_experiment(engine,ref,trace,monitor):
    import torch
    import memory_only
    from trellis2.modules.sparse import SparseTensor
    from trellis2.modules.attention import config as dense
    from trellis2.modules.sparse import config as sparse
    t3=prior.dependencies();p=engine._pipeline;r=ref['report'];runtime=t3.runtime_provenance();base=ref['base'];br=base['report']
    hub=Path(os.environ.get('HF_HOME','/runpod-volume/hf_cache'))/'hub';cached={k:(hub/k/'refs/main').read_text().strip() for k in r['cached_revisions'] if (hub/k/'refs/main').is_file()}
    require(all(runtime.get(k)==r['runtime'].get(k) for k in ('packages','sources')) and cached==r['cached_revisions'] and engine.model_id==br['model_id'],'Historical runtime differs')
    require(engine.low_vram and p.low_vram and dense.BACKEND=='flash_attn' and sparse.ATTN=='flash_attn' and torch.get_default_dtype()==torch.float32 and previous.canonical_params(p.shape_slat_sampler_params)==BASE_PARAMS and type(p.shape_slat_sampler).__name__=='FlowEulerGuidanceIntervalSampler','Unexpected sampler context')
    model=p.models['shape_slat_flow_model_1024'];require(model.in_channels==32,'Unexpected high-flow channels');q,n,thin=thin_inputs(ref);rows=[];baseline_exact=False
    with torch.no_grad():
        for label in VARIANTS:
            c=ref['thick_coords'] if label=='thick_replay' else q;ff=ref['thick_feats'] if label=='thick_replay' else thin;sample_seconds=0.
            if label!='thick_replay':require(baseline_exact,'Thick reference replay gate not passed')
            if label=='center_resample':
                seen=[];original=p.shape_slat_sampler.sample;start=time.monotonic()
                def observed(flow,noise,*args,**kwargs):
                    require(flow is model and not seen and not args and np.array_equal(old.host(noise.coords),q),'Unexpected high sampler invocation');require(previous.canonical_params({k:kwargs[k] for k in BASE_PARAMS})==BASE_PARAMS,'Sampler parameters changed')
                    for k,v in base['cond'].items():require(np.array_equal(old.host(kwargs[k]),v),'Conditioning changed '+k)
                    fixed=SparseTensor(torch.from_numpy(n.copy()).to(p.device),torch.from_numpy(q.copy()).to(p.device));require(np.array_equal(old.host(fixed.feats),n) and np.array_equal(old.host(fixed.coords),q),'Noise transfer mismatch');seen.append(True);return original(flow,fixed,**kwargs)
                monitor.mark(label+'_sample');print('Test 107',label,'high-shape sample',len(c),'tokens',flush=True)
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]),patch.object(p.shape_slat_sampler,'sample',observed):
                    torch.manual_seed(42);cond={k:torch.from_numpy(v.copy()).to(p.device) for k,v in base['cond'].items()};lat=p.sample_shape_slat(cond,model,torch.from_numpy(q.copy()).to(p.device),sampler_params={})
                fc=old.host(lat.coords);ff=old.host(lat.feats);require(len(seen)==1 and np.array_equal(fc,q) and ff.shape==(len(q),32) and ff.dtype.str=='<f4' and np.isfinite(ff).all(),'Invalid thin resampled latent');sample_seconds=time.monotonic()-start;del lat,cond
            row=dict(variant=label,tokens=len(c),coord_sha256=asha(c),latent_sha256=asha(ff),sample_seconds=sample_seconds)
            if label!='thick_replay':trace.arrays(label+'-high.npz',coords=c,feats=ff)
            gc.collect();torch.cuda.empty_cache();monitor.mark(label+'_raw');start=time.monotonic();print('Test 107',label,'raw decode',len(c),'tokens',flush=True)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(42);z=SparseTensor(torch.from_numpy(ff.copy()).to(p.device),torch.from_numpy(c.copy()).to(p.device))
                with memory_only.final_shape_decode():meshes,subs=p.decode_shape_slat(z,1536)
            require(len(meshes)==1,'Expected single raw mesh');m=meshes[0]
            if label=='thick_replay':
                spec=r['variants'][-1]['raw_mesh']
                for k,value in [('vertices',m.vertices),('faces',m.faces)]:require(list(value.shape)==spec[k]['shape'] and old.host(value[:1]).dtype.str==spec[k]['dtype'] and old.native_hash(value)==spec[k]['sha256'],'Historical thick raw mesh replay mismatch '+k)
                baseline_exact=True;row['raw_replay_exact']=True;row['raw_mesh']=spec
            else:row['raw_mesh']=capture(trace,label,m.vertices,m.faces)
            row['decode_capture_seconds']=time.monotonic()-start;rows.append(row);del z,m,meshes,subs;gc.collect();torch.cuda.empty_cache()
        require(baseline_exact,'Missing exact replay');trace.arrays('thin-inputs.npz',coords=q,noise=n,retained_feats=thin)
    return dict(baseline_exact=True,decoded_resolution=1536,variants=rows,runtime=runtime,cached_revisions=cached,thin_noise_sha256=asha(n))

def run(worker,event,body):
    t3=prior.dependencies();validate_request(body,t3.SCHEMA_VERSION);require(all(os.getenv(k)==v for k,v in FLAGS.items()),'Test 107 endpoint flags mismatch')
    job=t3.identifier(body['client_job_id']);fp=identity()
    with worker.lock:
        store=worker.store or t3.ArtifactStore(quota_bytes=int(os.environ['SPATIALA_VOLUME_QUOTA_BYTES']));root=store.job(job);dest=root/'diagnostic-manifest.json'
        if dest.exists():
            m=t3.read(dest);require(m['request_fingerprint']==fp and m['diagnostic']==MODE,'Existing diagnostic differs');return m
        m=t3.read(store.job(SOURCE_JOB)/'diagnostic-manifest.json');bm=t3.read(store.job(previous.SOURCE_JOB)/'diagnostic-manifest.json');ref=load_source(store.root/SOURCE_PREFIX,m,store.root/previous.SOURCE_PREFIX,bm);store.headroom(minimum=2*1024**3+BUDGET)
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
                    require(engine.status=='ready','Model initialization failed: '+str(engine.error));trace=old.Evidence(directory/'cavity-test107');evidence=gpu_experiment(engine,ref,trace,monitor);require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                require(monitor.report['observed_within_budget'],'Observed GPU memory exceeds budget')
                common.update(complete=True,outcome='thin_support_ablation_completed');index_sha=trace.finish(dict(common,**evidence));store.headroom();result=dict(common,schema_version=t3.SCHEMA_VERSION,status='diagnostic_completed',profile_prefix=trace.directory.relative_to(store.root).as_posix()+'/',index_sha256=index_sha,seconds=time.monotonic()-started,device_memory=monitor.report);t3.publish_json(dest,result);return result
            except Exception as error:
                if worker.engine is not None:
                    try:worker.engine._release_vram(offload_models=True)
                    except Exception:pass
                    worker.engine=None
                if trace is not None and not (trace.directory/'report.json').exists():
                    try:trace.finish(dict(common,complete=False,outcome='failed',error=str(error)[:2000]))
                    except Exception:pass
                t3.publish_json(root/'status.json',dict(status='FAILED',job_id=job,attempt_id=attempt,request_fingerprint=fp,error=str(error)[:2000]));raise
