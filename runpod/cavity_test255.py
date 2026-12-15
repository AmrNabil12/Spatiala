"""Test 255: pinned decoder-subdivision support-only ablation, no production edits."""
from __future__ import annotations
import gc
import hashlib
import io
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
import numpy as np

MODE = 'cavity-decoder-support-test255'
INPUT_SHA = '3e6cfc16f7792be90fb272a831d79816086b2360dbc63ca513843637d340086d'
SOURCE_INDEX = '31719d7b72fdcbf1c8a9b8902493a3d76876556bc7ce80803d4191a6776ec346'
BUDGET = 1024**3
CHUNK_ROWS = 1_000_000
FLAGS = dict(SPATIALA_WORKER_MODE='queue', SPATIALA_GPU_TIER='48',
             SPATIALA_QUALIFIED_PIPELINES='1536_cascade', SPATIALA_MEMORY_ONLY='1',
             SPATIALA_RELEASE_UPSAMPLE_CACHE='0', SPATIALA_1536_SPARSE_SDPA='1',
             SPATIALA_VANILLA_EXPORT='0', SPATIALA_CAVITY_TEST255='1')
SPEC = dict(test=255, resolution=1536, seed=42, source_index_sha256=SOURCE_INDEX,
            input_sha256=INPUT_SHA, variants=['baseline','support_only'],
            scope='only force required child support; no flag edits, no diffusion or export',
            budget_bytes=BUDGET)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_sha(a):
    return sha(np.ascontiguousarray(a).tobytes())


def load_input(path):
    p=Path(path)
    require(p.is_file() and p.stat().st_size <= 8*1024**2, 'Invalid Test 255 input size')
    data=p.read_bytes()
    require(sha(data)==INPUT_SHA, 'Test 255 input checksum mismatch')
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        require(set(z.files)=={'coords','feats','requested_cells','config_utf8','metadata_utf8',*(f'children_{i}' for i in range(4))}, 'Unexpected bundle members')
        a={k:z[k] for k in z.files}
    m=json.loads(a['metadata_utf8'].tobytes())
    require(m['source_index_sha256']==SOURCE_INDEX and m['test']==255, 'Source identity mismatch')
    c=a['coords']; f=a['feats']; q=a['requested_cells']
    require(c.shape==(28975,4) and c.dtype==np.int32 and np.all(c[:,0]==0) and c[:,1:].min()>=0 and c[:,1:].max()<96, 'Invalid baseline coordinates')
    require(f.shape==(28975,32) and f.dtype==np.float32 and np.isfinite(f).all(), 'Invalid baseline latent')
    require(array_sha(c)==m['latent_sha']['coords'] and array_sha(f)==m['latent_sha']['feats'], 'Latent checksum mismatch')
    require(q.shape==(161,3) and q.dtype==np.int32 and np.array_equal(q,np.unique(q,axis=0)) and q.min()>=0 and q.max()<1536,'Invalid target cells')
    require(len(np.unique(c,axis=0))==len(c), 'Duplicate latent coordinates')
    keys=lambda x:(x[:,0].astype(np.int64)*2048+x[:,1])*2048+x[:,2]
    require(np.isin(keys(q//16),keys(c[:,1:])).all(), 'Required high-latent parent absent')
    for i in range(4):
        ch=a[f'children_{i}']
        require(ch.dtype==np.int32 and np.array_equal(ch,np.unique(q//(8//2**i),axis=0)), 'Inconsistent ancestor schedule')
    return a,m


def find_rows(coords, xyz):
    """Exact coordinate matching on the tensor's device, no row-order assumption."""
    import torch
    require(coords.ndim==2 and coords.shape[1]==4 and coords.dtype in (torch.int32,torch.int64),'Unexpected sparse coordinates')
    require(bool((coords[:,0]==0).all()), 'Only a single batch is allowed')
    require(len(coords)>0, 'Empty coordinate tensor')
    xyz=torch.as_tensor(xyz, dtype=torch.int64, device=coords.device)
    require(xyz.ndim==2 and xyz.shape[1]==3, 'Invalid coordinate query')
    key=lambda x:(x[:,0].long()*2048+x[:,1].long())*2048+x[:,2].long()
    # Search a small target-key set in bounded coordinate chunks, not a full GPU sort.
    k,inverse=torch.unique(key(xyz),sorted=True,return_inverse=True)
    require(len(k)>0,'Empty coordinate query')
    matched=torch.full((len(k),),-1,dtype=torch.long,device=coords.device)
    counts=torch.zeros(len(k),dtype=torch.long,device=coords.device)
    for start in range(0,len(coords),CHUNK_ROWS):
        c=key(coords[start:start+CHUNK_ROWS,1:]); ix=torch.searchsorted(k,c)
        safe=ix.clamp(max=len(k)-1);ok=(ix<len(k)) & (k[safe]==c)
        pos=torch.nonzero(ok,as_tuple=False).flatten();hits=ix[pos]
        counts+=torch.bincount(hits,minlength=len(k))
        matched[hits]=pos+start
    require(bool((counts==1).all()),'Required parent/child coordinates missing or duplicated')
    return matched[inverse]


def force_child_logits(coords, feats, children):
    """Return a new logits tensor with exactly the requested nonpositive entries set to +1."""
    import torch
    require(tuple(feats.shape)==(len(coords),8) and feats.is_floating_point(),'Unexpected subdivision logits')
    children=np.asarray(children)
    require(children.ndim==2 and children.shape[1]==3 and np.array_equal(children,np.unique(children,axis=0)), 'Duplicate or invalid requested children')
    rows=find_rows(coords,children//2)
    bits=torch.as_tensor((children%2)@np.array([1,2,4]),dtype=torch.long,device=feats.device)
    values=feats[rows,bits]
    require(bool(torch.isfinite(values).all()), 'Nonfinite requested subdivision logits')
    off=values<=0
    out=feats.clone()
    out[rows[off],bits[off]]=1.0
    require(bool((out[rows,bits]>0).all()), 'Failed to force target support')
    return out, int(off.sum().item())


def native_array_hash(x, dtype):
    h=hashlib.sha256()
    require(len(x.shape)==2 and x.shape[1]==3 and len(x)>0, 'Invalid native mesh shape')
    for j in range(0,len(x),CHUNK_ROWS):
        a=np.ascontiguousarray(x[j:j+CHUNK_ROWS].detach().cpu().numpy())
        require(a.dtype==np.dtype(dtype), 'Native mesh dtype changed')
        h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def capture_mesh(trace, mesh):
    result={};nv=len(mesh.vertices)
    for name,x,dtype in [('vertices',mesh.vertices,'<f4'),('faces',mesh.faces,'<i4')]:
        require(len(x.shape)==2 and x.shape[1]==3 and 0<len(x)<=30_000_000, 'Mesh exceeds diagnostic limit')
        h=hashlib.sha256();chunks=[]
        for j in range(0,len(x),CHUNK_ROWS):
            a=np.ascontiguousarray(x[j:j+CHUNK_ROWS].detach().cpu().numpy())
            require(a.dtype==np.dtype(dtype),'Native mesh dtype changed')
            require(np.isfinite(a).all() if name=='vertices' else a.min()>=0 and a.max()<nv,'Invalid native mesh data')
            h.update(memoryview(a).cast('B'));filename=f'support-{name}-{len(chunks):03d}.npz'
            trace.arrays(filename,data=a);chunks.append(dict(name=filename,start=j,rows=len(a)))
        result[name]=dict(shape=list(x.shape),dtype=dtype,sha256=h.hexdigest(),chunks=chunks)
    return result


def gpu_experiment(engine, a, m, trace, monitor):
    import torch
    import memory_only
    from trellis2.modules.sparse import SparseTensor
    if __package__:
        from . import cavity_test3 as t3, cavity_upstream as upstream
    else:
        import cavity_test3 as t3
        import cavity_upstream as upstream
    p=engine._pipeline; shape=p.models['shape_slat_decoder']
    runtime=t3.runtime_provenance()
    require(all(runtime.get(k)==m['runtime'].get(k) for k in ('packages','sources')), 'Historical runtime package/source mismatch')
    hub=Path(os.environ.get('HF_HOME','/runpod-volume/hf_cache'))/'hub'
    cached={k:(hub/k/'refs/main').read_text().strip() for k in m['cached_revisions'] if (hub/k/'refs/main').is_file()}
    require(cached==m['cached_revisions'],'Historical checkpoint revision mismatch')
    require(engine.low_vram and p.low_vram and torch.get_default_dtype()==torch.float32,'Unexpected decoder context')
    require(len(shape.blocks)-1==4, 'Unexpected decoder subdivision structure')
    config=t3.Config.model_validate_json(a['config_utf8'].tobytes());windows=upstream.windows(config)
    rows=[]; baseline_ok=False
    with torch.no_grad():
        for label in SPEC['variants']:
            edit=label=='support_only'; require(not edit or baseline_ok, 'Baseline gate failed')
            monitor.mark(label+'_raw');start=time.monotonic();stage_records=[];raw_records=[]
            with ExitStack() as hooks:
                if edit:
                    for i,stage in enumerate(shape.blocks[:-1]):
                        block=stage[-1];require(getattr(block,'pred_subdiv',False) and hasattr(block,'to_subdiv'),'Unexpected subdivision block')
                        children=a[f'children_{i}'];limit=m['schedule'][i]['baseline_child_count'];limit+=max(2048,min(100_000,(limit+49)//50))
                        state={}
                        def hook(mod,args,out,children=children,state=state,i=i):
                            require(not state,'Repeated subdivision hook')
                            logits,n=force_child_logits(out.coords,out.feats,children)
                            state.update(stage=i,forced_nonpositive=n,requested_children=len(children),parent_rows=len(out.coords))
                            return out.replace(logits)
                        def check(mod,args,out,children=children,state=state,limit=limit):
                            require('forced_nonpositive' in state,'Subdivision hook did not execute');child,sub=out
                            require(len(child.coords)<=limit,'Child-count safety cap exceeded')
                            find_rows(child.coords,children);state['child_rows']=len(child.coords);stage_records.append(dict(state))
                        hooks.callback(block.to_subdiv.register_forward_hook(hook).remove)
                        hooks.callback(block.register_forward_hook(check).remove)
                def raw_hook(mod,args,out):
                    require(not raw_records,'Repeated raw field hook')
                    require(tuple(out.feats.shape)==(len(out.coords),7),'Unexpected raw field channels')
                    data=upstream.subset(out.coords,1536,windows,raw=out.feats)
                    hashes={k:array_sha(x) for k,x in data.items()}
                    if not edit:
                        require(hashes==m['raw_field_sha'],'Historical raw field replay mismatch')
                    else:
                        q=data['coords'][:,1:].astype(np.int64);key=lambda x:(x[:,0]*2048+x[:,1])*2048+x[:,2]
                        require(np.isin(key(a['requested_cells'].astype(np.int64)),key(q)).all(),'Requested cells absent from captured output')
                        trace.arrays('support-raw-field.npz',**data,source_rows=np.array(len(out.coords)))
                    raw_records.append(dict(hashes=hashes,source_rows=len(out.coords),captured_rows=len(data['coords'])))
                hooks.callback(shape.output_layer.register_forward_hook(raw_hook).remove)
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(42)
                    latent=SparseTensor(torch.from_numpy(a['feats'].copy()).to(p.device),torch.from_numpy(a['coords'].copy()).to(p.device))
                    with memory_only.final_shape_decode():
                        meshes,subs=p.decode_shape_slat(latent,1536)
                require(len(meshes)==1 and len(raw_records)==1,'Incomplete decoder output')
                mesh=meshes[0]
                row=dict(variant=label,raw_field=raw_records[0],subdivision=stage_records)
                if not edit:
                    for name,x,dtype in [('vertices',mesh.vertices,'<f4'),('faces',mesh.faces,'<i4')]:
                        spec=m['baseline_mesh'][name]
                        require(list(x.shape)==spec['shape'] and native_array_hash(x,dtype)==spec['sha256'],'Test 73 full native mesh replay mismatch: '+name)
                    row.update(raw_mesh=m['baseline_mesh'],exact_replay=True);baseline_ok=True
                else:
                    require([s['stage'] for s in stage_records]==[0,1,2,3],'Missing or reordered subdivision stages')
                    row['raw_mesh']=capture_mesh(trace,mesh)
                    row['all_requested_cells_present']=True
                row['seconds']=time.monotonic()-start;rows.append(row)
            del mesh,meshes,subs,latent;gc.collect();torch.cuda.empty_cache()
    return dict(variants=rows,baseline_exact=baseline_ok,runtime=runtime,cached_revisions=cached,decoded_resolution=1536)


def run(worker,event,body):
    if __package__:
        from . import cavity_test3 as t3, cavity_test87 as old
    else:
        import cavity_test3 as t3
        import cavity_test87 as old
    require(isinstance(body,dict) and set(body)=={'schema_version','diagnostic','client_job_id','input_sha256'} and type(body['schema_version']) is int and body['schema_version']==t3.SCHEMA_VERSION and body['diagnostic']==MODE and body['input_sha256']==INPUT_SHA,'Invalid Test 255 request')
    require(all(os.getenv(k)==v for k,v in FLAGS.items()),'Test 255 endpoint flags mismatch')
    job=t3.identifier(body['client_job_id']);fp=t3.fingerprint(INPUT_SHA,dict(diagnostic=MODE,spec=SPEC))
    with worker.lock:
        store=worker.store or t3.ArtifactStore(quota_bytes=int(os.environ['SPATIALA_VOLUME_QUOTA_BYTES']))
        root=store.job(job);dest=root/'diagnostic-manifest.json'
        if dest.exists():
            old_result=t3.read(dest);require(old_result['request_fingerprint']==fp and old_result['diagnostic']==MODE,'Existing diagnostic differs');return old_result
        source=(root/'test255-input.npz').resolve();require(source.is_relative_to(root.resolve()),'Input path escapes job directory');a,m=load_input(source)
        store.headroom(minimum=2*1024**3+BUDGET)
        with store.claim(job,fp,event.get('id')) as (attempt,directory):
            started=time.monotonic()
            common=dict(job_id=job,attempt_id=attempt,request_fingerprint=fp,diagnostic=MODE,revision=os.getenv('SPATIALA_REVISION','unknown'),input_sha256=INPUT_SHA,spec=SPEC)
            try:
                import torch
                policy=t3.validate_cuda(torch,'1536_cascade');require('6000 ada' in policy['name'].lower(),'RTX 6000 Ada required')
                monitor=t3.DeviceMemory(directory/'device-memory.json',torch.cuda,budget_bytes=policy['budget_bytes'])
                with monitor:
                    monitor.mark('loading_weights')
                    if worker.engine is None:worker.engine=t3.Trellis2Engine()
                    engine=worker.engine
                    if engine.status!='ready':engine._load_worker()
                    require(engine.status=='ready','Model initialization failed: '+str(engine.error))
                    trace=old.Evidence(directory/'cavity-test255')
                    result=gpu_experiment(engine,a,m,trace,monitor)
                    require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                require(monitor.report['observed_within_budget'],'Observed GPU memory exceeds budget')
                common.update(complete=True,outcome='support_only_capture_completed')
                index_sha=trace.finish(dict(common,**result));store.headroom()
                manifest=dict(common,schema_version=t3.SCHEMA_VERSION,status='diagnostic_completed',profile_prefix=trace.directory.relative_to(store.root).as_posix()+'/',index_sha256=index_sha,seconds=time.monotonic()-started,device_memory=monitor.report)
                t3.publish_json(dest,manifest);return manifest
            except Exception as error:
                if worker.engine is not None:
                    try:worker.engine._release_vram(offload_models=True)
                    except Exception:pass
                    worker.engine=None
                t3.publish_json(root/'status.json',dict(status='FAILED',job_id=job,attempt_id=attempt,request_fingerprint=fp,error=str(error)[:2000]));raise


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='CPU-only Test 255 input preflight');p.add_argument('input',type=Path);args=p.parse_args()
    a,m=load_input(args.input);print(json.dumps(dict(passed=True,requested_cells=len(a['requested_cells']),schedule=m['schedule'],input_sha256=INPUT_SHA),indent=2))
