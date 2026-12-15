"""Independent paired benchmark: baseline-only strict-1536 raw geometry capture.
No benchmark labels, reference mesh, camera, masks or ground truth enter inference.
"""
from __future__ import annotations
import gc
import hashlib
import io
import json
import os
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
if __package__:
    from . import cavity_test73 as prior
else:
    import cavity_test73 as prior

MODE='cavity-independent-baseline-test87'
FLAGS=dict(prior.FLAGS,SPATIALA_CAVITY_TEST73='0',SPATIALA_CAVITY_TEST87='1')
# Independent benchmark extension: exact pinned input bytes only.
INPUTS=frozenset((
    'ba358b9de2720342063200e0407a7e0826884a1f340471ea067fab43eb3bb1c5',  # box_closed
    'ff919705acc179318e5b5d8d2b5a5f7fa367749b2b9219d5ecc490e1a73233e5',  # box_recess
    'c71aa1c7bb309207f556e88a74fbd66e4d20537d7e4907d41c8ff1b496d5e832',  # round_closed
    'b3008fefc5c0ebe6841447dd33a3a0b79e237f2c164c4a0591f2abae3f490c3c',  # round_recess
    '2474404bd84409ffb90839690e860d04149367fb4f7b39728eefda0463ed9b6d',  # slot_closed
    'dc85e5ab04d910283b1968c6344c1fe039c48dffd080c216fae87a73e7e10fb6',  # slot_recess
    'fb4001b3ca27329f46f52dacc75da60b55492bc0c9650578a72e5932edadab7f',  # slot_through: intentional opening negative control
    '8eea5c6ef852228d6b58e9a9e61e18a73a5b3a92c24e6eeaa5436bfc0373926c',  # holdout_box52_a: Test 170 independent input
    '042b8d80ef1da14a2396f2793c4a29cdc2b822e38b0f676169283731db5466d6',  # holdout_box52_b: Test 170 independent input
))
BUDGET=prior.BUDGET
SPEC=dict(seed=42,pipeline='1536_cascade',resolution=1536,preprocess_image=True,
          max_high_tokens=65536,raw_only=True,decode_replay=True,space='upstream',
          chunk_rows=prior.CHUNK_ROWS,budget_bytes=BUDGET)
require=prior.require


def identity(sha):
    return prior.dependencies().fingerprint(sha,dict(diagnostic=MODE,spec=SPEC))


def validate_request(body,schema):
    require(isinstance(body,dict) and set(body)=={'schema_version','diagnostic','client_job_id','input_sha256'}
            and type(body['schema_version']) is int and body['schema_version']==schema
            and body['diagnostic']==MODE and body['input_sha256'] in INPUTS,'Invalid Test 87 request')


class Evidence:
    def __init__(self,directory):
        self.directory=Path(directory); self.directory.mkdir(exist_ok=False,parents=True)
        self.files={};self.remaining=BUDGET
    def save(self,name,data):
        require(Path(name).name==name and name not in self.files and name!='index.json','Invalid evidence name')
        require(0<len(data)<=32*1024**2 and len(data)<=self.remaining-1024**2,'Diagnostic storage limit')
        with (self.directory/name).open('xb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        self.remaining-=len(data); self.files[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    def arrays(self,name,**arrays):
        stream=io.BytesIO(); np.savez_compressed(stream,**arrays); self.save(name,stream.getvalue())
    def finish(self,report):
        self.save('report.json',json.dumps(report,sort_keys=True,allow_nan=False).encode())
        data=json.dumps(self.files,sort_keys=True).encode()
        require(len(data)<=1024**2,'Oversized index')
        with (self.directory/'index.json').open('xb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        return hashlib.sha256(data).hexdigest()


def host(t):
    return np.ascontiguousarray(t.detach().cpu().numpy())


def native_hash(t):
    digest=hashlib.sha256()
    for i in range(0,len(t),prior.CHUNK_ROWS):
        digest.update(memoryview(host(t[i:i+prior.CHUNK_ROWS])).cast('B'))
    return digest.hexdigest()


def gpu_experiment(engine,image,trace,monitor):
    import torch
    import memory_only
    from trellis2.modules.sparse import SparseTensor
    if __package__:
        from .server import sparse_structure_attention
    else:
        from server import sparse_structure_attention
    p=engine._pipeline
    require(engine.low_vram and p.low_vram and torch.get_default_dtype()==torch.float32,'Unexpected runtime context')
    t3=prior.dependencies()
    high=p.models['shape_slat_flow_model_1024']; low=p.models['shape_slat_flow_model_512']
    times={}; seen=[]; started=time.monotonic()
    def mark(name):
        monitor.mark(name); print('Test 87',name,flush=True);return time.monotonic()
    original=p.shape_slat_sampler.sample
    def observed(flow,noise,*args,**kwargs):
        label='low' if flow is low else 'high' if flow is high else None
        require(label is not None and label==('low' if not seen else 'high') and len(seen)<2,'Unexpected sampler call')
        c=host(noise.coords); n=host(noise.feats)
        require(c.ndim==2 and c.shape[1]==4 and len(c)==len(n) and np.isfinite(n).all(),'Invalid sampler input')
        if label=='high':
            require(len(c)<=SPEC['max_high_tokens'] and c[:,0].min()==0 and c[:,0].max()==0 and
                    c[:,1:].min()>=0 and c[:,1:].max()<96,'Strict 1536 high-token or coordinate limit exceeded')
            trace.arrays('high-noise.npz',coords=c,noise=n)
        trace.arrays(label+'-initial-coords.npz',coords=c)
        seen.append(dict(stage=label,tokens=len(c),coords_sha256=hashlib.sha256(c.tobytes()).hexdigest(),params={k:v for k,v in kwargs.items() if k not in ('cond','neg_cond','verbose','tqdm_desc')}))
        return original(flow,noise,*args,**kwargs)
    with torch.no_grad():
        t=mark('conditioning'); processed=p.preprocess_image(image)
        b=io.BytesIO();processed.save(b,format='PNG');trace.save('processed.png',b.getvalue())
        # Match upstream run ordering: seed after preprocessing, before both conditioning calls.
        torch.manual_seed(42)
        c512=p.get_cond([processed],512);c1024=p.get_cond([processed],1024)
        trace.arrays('cond-1024.npz',**{k:host(v) for k,v in c1024.items()})
        times['conditioning']=time.monotonic()-t
        t=mark('sparse_structure')
        with sparse_structure_attention(p,'1536_cascade'):
            coords=p.sample_sparse_structure(c512,32,1,{})
        trace.arrays('sparse-coords.npz',coords=host(coords));times['sparse_structure']=time.monotonic()-t
        t=mark('shape_cascade')
        # Disable token-driven fallback, with separate fail-closed high-token cap in observed().
        with patch.object(p.shape_slat_sampler,'sample',observed):
            latent,res=p.sample_shape_slat_cascade(c512,c1024,low,high,512,1536,coords,{},2**31-1)
        require(res==1536 and [r['stage'] for r in seen]==['low','high'],'Strict resolution or sampler sequence mismatch')
        f,c=host(latent.feats),host(latent.coords)
        require(np.isfinite(f).all() and len(f)==len(c)==seen[1]['tokens'] and hashlib.sha256(c.tobytes()).hexdigest()==seen[1]['coords_sha256'],'Invalid final shape latent')
        trace.arrays('high-latent.npz',coords=c,feats=f);times['shape_cascade']=time.monotonic()-t
        del coords,c512,c1024,latent;gc.collect();torch.cuda.empty_cache()
        # Replay from native saved arrays twice; this validates decode repeatability, not full diffusion replay.
        layout=None
        for label in ('baseline_raw','raw_replay'):
            t=mark(label)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(42)
                z=SparseTensor(torch.from_numpy(f.copy()).to(p.device),torch.from_numpy(c.copy()).to(p.device))
                with memory_only.final_shape_decode(): meshes,subs=p.decode_shape_slat(z,1536)
            require(len(meshes)==1,'Expected single mesh')
            m=meshes[0]
            if layout is None:
                layout=prior.capture_mesh(trace,'baseline',m.vertices,m.faces)
            else:
                for key,value in [('vertices',m.vertices),('faces',m.faces)]:
                    spec=layout[key]
                    require(list(value.shape)==spec['shape'] and host(value[:1]).dtype.str==spec['dtype'] and
                            native_hash(value)==spec['sha256'],'Raw decoder replay mismatch: '+key)
            del z,m,meshes,subs;gc.collect();torch.cuda.empty_cache();times[label]=time.monotonic()-t
    hub=Path(os.environ.get('HF_HOME','/runpod-volume/hf_cache'))/'hub'
    cached={p.parent.parent.name:p.read_text().strip() for p in hub.glob('*/refs/main')}
    return dict(raw_mesh=layout,decoded_resolution=res,high_tokens=len(c),sampler_calls=seen,
                sparse_sampler_params=p.sparse_structure_sampler_params,shape_sampler_params=p.shape_slat_sampler_params,
                runtime=t3.runtime_provenance(),cached_revisions=cached,model_id=engine.model_id,
                times=times,seconds=time.monotonic()-started,raw_replay_exact=True)


def run(worker,event,body):
    t3=prior.dependencies();validate_request(body,t3.SCHEMA_VERSION)
    require(all(os.getenv(k)==v for k,v in FLAGS.items()),'Test 87 endpoint flags do not match')
    sha=body['input_sha256']; job=t3.identifier(body['client_job_id']);fp=identity(sha)
    with worker.lock:
        store=worker.store or t3.ArtifactStore(quota_bytes=int(os.environ['SPATIALA_VOLUME_QUOTA_BYTES']))
        root=store.job(job); dest=root/'diagnostic-manifest.json'
        if dest.exists():
            existing=t3.read(dest);require(existing['request_fingerprint']==fp and existing['diagnostic']==MODE,'Existing diagnostic differs');return existing
        source=root/'input.png'
        require(source.resolve().is_relative_to(root.resolve()) and source.stat().st_size<=32*1024**2 and t3.sha256_file(source)==sha,'Staged source mismatch')
        from PIL import Image
        with Image.open(source) as im:
            require(im.format=='PNG' and im.size==(768,768) and im.mode=='RGBA','Unexpected benchmark PNG');image=im.copy()
        store.headroom(minimum=2*1024**3+BUDGET)
        with store.claim(job,fp,event.get('id')) as (attempt,directory):
            started=time.monotonic()
            try:
                import torch
                policy=t3.validate_cuda(torch,'1536_cascade');require('6000 ada' in policy['name'].lower(),'RTX 6000 Ada required')
                monitor=t3.DeviceMemory(directory/'device-memory.json',torch.cuda,budget_bytes=policy['budget_bytes'])
                with monitor:
                    monitor.mark('loading_weights')
                    if worker.engine is None: worker.engine=t3.Trellis2Engine()
                    engine=worker.engine
                    if engine.status!='ready': engine._load_worker()
                    require(engine.status=='ready','Model initialization failed: '+str(engine.error))
                    trace=Evidence(directory/'cavity-test87')
                    evidence=gpu_experiment(engine,image,trace,monitor)
                    require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                require(monitor.report['observed_within_budget'],'Observed GPU memory exceeds budget')
                common=dict(job_id=job,attempt_id=attempt,input_sha256=sha,request_fingerprint=fp,
                            diagnostic=MODE,revision=os.getenv('SPATIALA_REVISION','unknown'),complete=True,
                            outcome='baseline_capture_completed',spec=SPEC)
                index_sha=trace.finish(dict(common,**evidence));store.headroom()
                result=dict(common,schema_version=t3.SCHEMA_VERSION,status='diagnostic_completed',
                    profile_prefix=trace.directory.relative_to(store.root).as_posix()+'/',index_sha256=index_sha,
                    seconds=time.monotonic()-started,device_memory=monitor.report)
                t3.publish_json(dest,result);return result
            except Exception as error:
                if worker.engine is not None:
                    try: worker.engine._release_vram(offload_models=True)
                    except Exception: pass
                    worker.engine=None
                t3.publish_json(root/'status.json',dict(status='FAILED',job_id=job,attempt_id=attempt,request_fingerprint=fp,error=str(error)[:2000]))
                raise


def reconstruct(paths,output):
    """Offline verified one-case reconstruction, disk-backed NPYs. No model imports."""
    from contextlib import ExitStack
    import zipfile
    output=Path(output)
    with ExitStack() as stack:
        zs=[stack.enter_context(zipfile.ZipFile(p)) for p in paths];require(bool(zs),'No archive parts')
        meta={}
        for name in prior.COMMON:
            for z in zs:
                require(z.namelist().count(name)==1 and z.getinfo(name).file_size<=1024**2,'Missing or oversized metadata')
                b=z.read(name)
                if name in meta:require(meta[name]==b,'Archive identity differs')
                else:meta[name]=b
        m=json.loads(meta['diagnostic-manifest.json']);r=json.loads(meta['job-receipt.json'])
        require(m.get('diagnostic')==MODE and m.get('status')=='diagnostic_completed' and m.get('complete') is True and
                m.get('outcome')=='baseline_capture_completed' and m.get('spec')==SPEC and m.get('input_sha256') in INPUTS and
                m['device_memory']==json.loads(meta['device-memory.json']) and m['device_memory']['observed_within_budget'] is True,'Invalid capture manifest')
        require(m['job_id']==r['client_job_id'] and all(m[k]==r[k] for k in ('revision','request_fingerprint','diagnostic','input_sha256')),'Receipt mismatch')
        require(hashlib.sha256(meta['index.json']).hexdigest()==m['index_sha256'],'Index checksum mismatch')
        index=prior.check_index(json.loads(meta['index.json']));locations={}
        for z in zs:
            require(len(z.namelist())==len(set(z.namelist())),'Duplicate ZIP member')
            for name in z.namelist():
                if name in prior.COMMON:continue
                require(name in index and name not in locations and z.getinfo(name).file_size==index[name]['bytes'],'Unexpected, duplicate or wrong-size artifact')
                locations[name]=z
        require(set(locations)==set(index),'Incomplete archive set')
        def read(name):
            b=locations[name].read(name);require(hashlib.sha256(b).hexdigest()==index[name]['sha256'],'Artifact checksum mismatch: '+name);return b
        for name in index:read(name)
        report=json.loads(read('report.json'))
        require(all(report[k]==m[k] for k in ('job_id','attempt_id','revision','request_fingerprint','diagnostic','input_sha256','complete','outcome','spec')) and
                report['decoded_resolution']==1536 and report['raw_replay_exact'] is True,'Report or replay mismatch')
        output.mkdir(parents=True,exist_ok=False)
        nv=report['raw_mesh']['vertices']['shape'][0];used=set()
        for key,dtype in [('vertices','<f4'),('faces','<i4')]:
            spec=report['raw_mesh'][key];rows=spec['shape'][0]
            require(type(rows) is int and 0<rows<=100_000_000 and spec['shape']==[rows,3] and spec['dtype']==dtype,'Mesh metadata mismatch')
            a=np.lib.format.open_memmap(output/f'baseline-{key}.npy',mode='w+',dtype=dtype,shape=(rows,3));h=hashlib.sha256();start=0
            for i,ch in enumerate(spec['chunks']):
                name=f'baseline-{key}-{i:03d}.npz';size=min(prior.CHUNK_ROWS,rows-start)
                require(size>0 and ch==dict(name=name,start=start,rows=size) and name not in used,'Chunk coverage mismatch')
                used.add(name);b=read(name)
                with zipfile.ZipFile(io.BytesIO(b)) as z:
                    require(z.namelist()==['data.npy'] and z.getinfo('data.npy').file_size<=size*12+1024,'Invalid NPZ')
                with np.load(io.BytesIO(b),allow_pickle=False) as z:part=z['data']
                require(part.dtype.str==dtype and part.shape==(size,3) and part.flags.c_contiguous,'Invalid chunk')
                if key=='vertices':require(np.isfinite(part).all(),'Nonfinite vertex')
                else:require(part.min()>=0 and part.max()<nv,'Face index out of bounds')
                h.update(memoryview(part).cast('B'));a[start:start+size]=part;start+=size
            require(start==rows and h.hexdigest()==spec['sha256'],'Full array checksum mismatch');a.flush();del a
        for name in index:
            if name not in used:(output/name).write_bytes(read(name))
        (output/'diagnostic-manifest.json').write_bytes(meta['diagnostic-manifest.json'])
        (output/'VERIFIED').write_text('All indexed artifacts and both mesh arrays verified.\n')
        return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Offline exact reconstruction of a single Test 87 case');p.add_argument('--output',type=Path,required=True);p.add_argument('archives',type=Path,nargs='+');a=p.parse_args();reconstruct(a.archives,a.output)
