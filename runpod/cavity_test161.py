"""Test161: bounded decoder-only transplant on pinned Test114 shape latents."""
from __future__ import annotations
import gc,hashlib,io,json,os,re,time,zipfile
from pathlib import Path
import numpy as np
if __package__:
    from . import cavity_test156 as prior
else:
    import cavity_test156 as prior
MODE='cavity-local-latent-test161'
FLAGS=dict(prior.FLAGS,SPATIALA_CAVITY_TEST156='0',SPATIALA_CAVITY_TEST161='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
BUNDLE_BYTES=5161363
BUNDLE_SHA='4c353035d11943c7f101a0a0d615a2ae631a8af4b78ad23e0750c3c2664aca37'
MANIFEST_SHA='7da9fde67eff4592283b52ecefd6266d36cefcbe09b35e4226106904e78f05e8'
OUTPUT_BUDGET=512*1024**2
HEADROOM=2*1024**3
RADII=(0,1,3)
VARIANTS=('baseline','image70','local0','local1','local3')
SPEC=dict(resolution=1536,seed=42,source='Test114',manifest_sha256=MANIFEST_SHA,radii=list(RADII),metric='chebyshev_high_grid',diffusion=False,raw_only=True,production_authorization=False)
require=prior.require
sha=lambda x:hashlib.sha256(x).hexdigest()
def asha(a):return sha(memoryview(np.ascontiguousarray(a)).cast('B'))
def deps():return prior.prior.prior.dependencies()
def identity():return deps().fingerprint(BUNDLE_SHA,dict(diagnostic=MODE,spec=SPEC))
def verify_bundle(bundle):
    p=Path(bundle);require(p.is_file() and p.stat().st_size==BUNDLE_BYTES and prior.encoder.sha(p)==BUNDLE_SHA,'Test161 bundle checksum mismatch')
def validate_request(body,schema):
    require(isinstance(body,dict) and set(body)=={'schema_version','diagnostic','client_job_id','input_sha256'} and type(body['schema_version']) is int and body['schema_version']==schema and body['diagnostic']==MODE and body['input_sha256']==BUNDLE_SHA and isinstance(body['client_job_id'],str) and re.fullmatch('[0-9a-f]{32}',body['client_job_id']),'Invalid Test161 request')
def load_bundle(bundle):
    verify_bundle(bundle)
    with zipfile.ZipFile(bundle) as z:
        require(len(z.namelist())==3 and set(z.namelist())=={'manifest.json','baseline-high.npz','image70-high.npz'},'Unexpected bundle members')
        raw=z.read('manifest.json');require(sha(raw)==MANIFEST_SHA,'Manifest mismatch');m=json.loads(raw);data={}
        for label,n in [('baseline',21147),('image70',22323)]:
            name=label+'-high.npz';info=m['files'][name];require(z.getinfo(name).file_size==info['bytes']<=8*1024**2,'Unexpected latent size');b=z.read(name);require(sha(b)==info['sha256'],'Latent bytes mismatch')
            with np.load(io.BytesIO(b),allow_pickle=False) as a:
                require(set(a.files)=={'coords','feats'},'Unexpected latent keys');c=a['coords'];f=a['feats'];require(c.shape==(n,4) and c.dtype.str=='<i4' and f.shape==(n,32) and f.dtype.str=='<f4' and np.isfinite(f).all() and (c[:,0]==0).all() and (c[:,1:]>=0).all() and (c[:,1:]<96).all() and len(np.unique(c,axis=0))==n,'Unexpected latent layout');data[label]=(c,f)
    return raw,m,data

def make_variants(m,data):
    c,f=data['baseline'];q,g=data['image70'];mapping={tuple(x):i for i,x in enumerate(q)};require(all(tuple(x) in mapping for x in c),'Original coordinate missing');ix=np.array([mapping[tuple(x)] for x in c]);new=np.ones(len(q),bool);new[ix]=False;require(np.array_equal(q[ix],c) and new.sum()==1176,'Unexpected added support');d=np.empty(len(c),np.int32)
    # Chunked exact integer distance: no SciPy dependency in worker.
    for i in range(0,len(c),128):
        block=c[i:i+128,1:];d[i:i+len(block)]=np.max(np.abs(block[:,None,:]-q[new,1:][None,:,:]),axis=2).min(axis=1)
    out=dict(data)
    for r in RADII:
        name=f'local{r}';keep=d>r;h=g.copy();h[ix[keep]]=f[keep];meta=m['variants'][name]
        require(meta==dict(radius=r,retained=int(keep.sum()),resampled=int((~keep).sum()),coord_sha256=asha(q),latent_sha256=asha(h)) and np.array_equal(h[new],g[new]) and np.array_equal(h[ix[keep]],f[keep]) and np.array_equal(h[ix[~keep]],g[ix[~keep]]),'Local latent mismatch');out[name]=(q,h)
    return out

def safe_policy(policy):
    require('6000 ada' in policy['name'].lower() and policy['tier']==48 and policy['budget_bytes']==min(48000000000,policy['total_bytes']-512*1024**2) and 0<policy['budget_bytes']<=48000000000,'Unexpected GPU policy')

def check_replay(m,label,v,f):
    for k,a in [('vertices',v),('faces',f)]:
        spec=m['raw'][label][k];require(list(a.shape)==spec['shape'] and prior.prior.old.host(a[:1]).dtype.str==spec['dtype'] and prior.prior.old.native_hash(a)==spec['sha256'],'Historical raw replay mismatch '+label+' '+k)

def capture_raw(trace,label,v,f):
    require(label in VARIANTS[2:],'Invalid capture variant');layout={}
    for k,a,dtype in [('vertices',v,'<f4'),('faces',f,'<i4')]:
        require(len(a.shape)==2 and a.shape[1]==3 and 0<len(a)<=100_000_000,'Invalid raw mesh size');h=hashlib.sha256();chunks=[]
        for i in range(0,len(a),1000000):
            b=prior.prior.old.host(a[i:i+1000000]) if hasattr(a,'detach') else np.ascontiguousarray(a[i:i+1000000]);require(b.dtype.str==dtype and b.shape==(min(1000000,len(a)-i),3),'Unexpected mesh chunk');require(np.isfinite(b).all() if k=='vertices' else b.min()>=0 and b.max()<len(v),'Invalid mesh data');h.update(memoryview(b).cast('B'));name=f'{label}-{k}-{len(chunks):03d}.npz';trace.arrays(name,data=b);chunks.append(dict(name=name,start=i,rows=len(b)))
        layout[k]=dict(shape=[len(a),3],dtype=dtype,sha256=h.hexdigest(),chunks=chunks)
    return layout

def gpu_experiment(engine,m,variants,trace,monitor):
    import torch,memory_only
    from trellis2.modules.sparse import SparseTensor
    from trellis2.modules.attention import config as dense
    from trellis2.modules.sparse import config as sparse
    p=engine._pipeline;runtime=deps().runtime_provenance();require(all(runtime.get(k)==m['runtime'][k] for k in ('packages','sources')),'Historical runtime mismatch');require(engine.low_vram and p.low_vram and engine.model_id=='microsoft/TRELLIS.2-4B' and dense.BACKEND=='flash_attn' and sparse.ATTN=='flash_attn' and torch.get_default_dtype()==torch.float32,'Unexpected decoder context');rows=[]
    with torch.no_grad():
        for label in VARIANTS:
            c,f=variants[label];monitor.mark(label+'_raw');start=time.monotonic();print('Test161 raw decode',label,len(c),flush=True)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(42);z=SparseTensor(torch.from_numpy(f.copy()).to(p.device),torch.from_numpy(c.copy()).to(p.device));require(np.array_equal(prior.prior.old.host(z.coords),c) and np.array_equal(prior.prior.old.host(z.feats),f),'Latent transfer mismatch')
                with memory_only.final_shape_decode():meshes,subs=p.decode_shape_slat(z,1536)
            require(len(meshes)==1,'Expected single raw mesh');mesh=meshes[0];row=dict(variant=label,tokens=len(c),coord_sha256=asha(c),latent_sha256=asha(f))
            if label in VARIANTS[:2]:
                check_replay(m,label,mesh.vertices,mesh.faces);row.update(raw_replay_exact=True,raw_mesh=m['raw'][label])
            else:row['raw_mesh']=capture_raw(trace,label,mesh.vertices,mesh.faces)
            row['seconds']=time.monotonic()-start;rows.append(row);del mesh,meshes,subs,z;gc.collect();torch.cuda.empty_cache()
    return dict(variants=rows,runtime=runtime,decoded_resolution=1536,baseline_exact=True,full_correction_exact=True)

def validate_evidence(report,m,index):
    require(report['baseline_exact'] is True and report['full_correction_exact'] is True and report['decoded_resolution']==1536 and [r['variant'] for r in report['variants']]==list(VARIANTS),'Replay or variant mismatch');expected={'report.json','input-manifest.json'}
    for row in report['variants']:
        name=row['variant'];layout=row['raw_mesh']
        if name in VARIANTS[:2]:require(row['raw_replay_exact'] is True and layout==m['raw'][name],'Historical replay mismatch');continue
        meta=m['variants'][name];require(row['coord_sha256']==meta['coord_sha256'] and row['latent_sha256']==meta['latent_sha256'] and row['tokens']==22323,'Unexpected local latents')
        for k,dtype in [('vertices','<f4'),('faces','<i4')]:
            info=layout[k];require(info['dtype']==dtype and len(info['shape'])==2 and info['shape'][1]==3 and 0<info['shape'][0]<=100000000 and re.fullmatch('[0-9a-f]{64}',info['sha256']),'Invalid mesh metadata');offset=0
            for i,ch in enumerate(info['chunks']):
                n=f'{name}-{k}-{i:03d}.npz';require(ch==dict(name=n,start=offset,rows=min(1000000,info['shape'][0]-offset)) and ch['rows']>0 and n not in expected,'Invalid mesh chunk layout');expected.add(n);offset+=ch['rows']
            require(offset==info['shape'][0],'Incomplete mesh chunks')
    require(set(index)==expected and sum(v['bytes'] for v in index.values())<=OUTPUT_BUDGET,'Unexpected output evidence')

def validate_chunks(folder,report):
    for row in report['variants'][2:]:
        nv=row['raw_mesh']['vertices']['shape'][0]
        for k,info in row['raw_mesh'].items():
            h=hashlib.sha256()
            for ch in info['chunks']:
                with np.load(Path(folder)/ch['name'],allow_pickle=False) as a:
                    require(set(a.files)=={'data'},'Invalid chunk keys');b=a['data'];require(b.shape==(ch['rows'],3) and b.dtype.str==info['dtype'] and (np.isfinite(b).all() if k=='vertices' else b.min()>=0 and b.max()<nv),'Invalid native chunk');h.update(memoryview(np.ascontiguousarray(b)).cast('B'))
            require(h.hexdigest()==info['sha256'],'Native aggregate checksum mismatch')

def run(worker,event,body):
    t3=deps();validate_request(body,t3.SCHEMA_VERSION);require(all(os.getenv(k)==v for k,v in FLAGS.items()),'Test161 flags mismatch');require(os.getenv('SPATIALA_VOLUME_QUOTA_BYTES')=='24000000000','Volume quota mismatch');rev=os.getenv('SPATIALA_REVISION','');require(re.fullmatch('[0-9a-f]{40}',rev) and os.getenv('commit_id')==rev,'Revision mismatch');job=t3.identifier(body['client_job_id']);fp=identity()
    with worker.lock:
        store=worker.store or t3.ArtifactStore(quota_bytes=24000000000);root=store.job(job);dest=root/'diagnostic-manifest.json'
        if dest.exists():
            r=t3.read(dest);require(r['request_fingerprint']==fp and r['diagnostic']==MODE and r['revision']==rev,'Existing diagnostic differs');return r
        require(worker.engine is None,'Fresh diagnostic worker required');bundle=root/'latent-input.zip';raw,m,data=load_bundle(bundle);variants=make_variants(m,data);store.headroom(minimum=HEADROOM+OUTPUT_BUDGET)
        with store.claim(job,fp,event.get('id')) as (attempt,directory):
            start=time.monotonic();stage='gpu_policy';trace=None;common=dict(job_id=job,attempt_id=attempt,input_sha256=BUNDLE_SHA,request_fingerprint=fp,diagnostic=MODE,revision=rev,spec=SPEC)
            try:
                import torch
                policy=t3.validate_cuda(torch,'1536_cascade');safe_policy(policy);print('Test161 GPU policy',policy,flush=True);stage='memory_monitor';monitor=t3.DeviceMemory(directory/'device-memory.json',torch.cuda,budget_bytes=policy['budget_bytes'])
                with monitor:
                    stage='cached_revisions';hub=Path(os.environ.get('HF_HOME','/missing'))/'hub';require(hub==Path('/runpod-volume/hf_cache/hub'),'Unexpected HF_HOME');require(all((hub/k/'refs/main').is_file() and (hub/k/'refs/main').read_text().strip()==v for k,v in m['cached_revisions'].items()),'Historical cache revisions differ');stage='loading_weights';monitor.mark(stage);worker.engine=t3.Trellis2Engine();engine=worker.engine
                    if engine.status!='ready':engine._load_worker()
                    require(engine.status=='ready','Model initialization failed');trace=prior.prior.old.Evidence(directory/'cavity-test161');trace.remaining=OUTPUT_BUDGET+1024**2;stage='decoder_experiment';evidence=gpu_experiment(engine,m,variants,trace,monitor);stage='cleanup';require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                stage='finalize_evidence';require(monitor.report['observed_within_budget'],'GPU budget exceeded');trace.save('input-manifest.json',raw);common.update(complete=True,outcome='COMPLETED_DIAGNOSTIC_ONLY');report=dict(common,**evidence);index_sha=trace.finish(report);validate_evidence(report,m,trace.files);store.headroom();result=dict(common,schema_version=t3.SCHEMA_VERSION,status='diagnostic_completed',profile_prefix=trace.directory.relative_to(store.root).as_posix()+'/',index_sha256=index_sha,seconds=time.monotonic()-start,device_memory=monitor.report);t3.publish_json(dest,result);return result
            except Exception as error:
                if worker.engine is not None:
                    try:worker.engine._release_vram(offload_models=True)
                    except Exception:pass
                    worker.engine=None
                t3.publish_json(root/'status.json',dict(status='FAILED',job_id=job,attempt_id=attempt,request_fingerprint=fp,stage=stage,error=type(error).__name__));raise RuntimeError('Test161 failed at '+stage+': '+type(error).__name__) from None
