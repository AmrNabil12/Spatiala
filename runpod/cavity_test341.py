"""Test 341: exact historical shape replay, followed by native material capture.
Diagnostic only. No mesh correction, baking, remeshing or export.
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

MODE = 'cavity-material-capture-test341'
INPUT_SHA = '456511995b708a1e116067db2d657d7fcd5a11b9baf875b13a4d3c250954f491'
SOURCE_INDEX = '31719d7b72fdcbf1c8a9b8902493a3d76876556bc7ce80803d4191a6776ec346'
BUDGET = 256*1024**2
CHUNK = 250_000
FLAGS = dict(SPATIALA_WORKER_MODE='queue',SPATIALA_GPU_TIER='48',
             SPATIALA_QUALIFIED_PIPELINES='1536_cascade',SPATIALA_MEMORY_ONLY='1',
             SPATIALA_RELEASE_UPSAMPLE_CACHE='0',SPATIALA_1536_SPARSE_SDPA='1',
             SPATIALA_VANILLA_EXPORT='0',SPATIALA_CAVITY_TEST255='0',SPATIALA_CAVITY_TEST341='1')
SPEC = dict(test=341,resolution=1536,seed=42,source_index_sha256=SOURCE_INDEX,
            input_sha256=INPUT_SHA,max_high_tokens=65536,roi_lo=[105,1426,723],
            roi_hi=[297,1533,872],budget_bytes=BUDGET,
            scope='historical conditioning/sparse/shape replay; native texture latent and decoded PBR ROI; no geometry edits or export')
LAYOUT = dict(base_color=[0,3],metallic=[3,4],roughness=[4,5],alpha=[5,6])

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(data): return hashlib.sha256(data).hexdigest()

def host(x): return np.ascontiguousarray(x.detach().cpu().numpy())

def describe(a):
    return dict(shape=list(a.shape),dtype=a.dtype.str,sha256=sha(a.tobytes()))

def load_input(path):
    path=Path(path);require(path.is_file() and path.stat().st_size<=4*1024**2,'Invalid Test 341 input size')
    data=path.read_bytes();require(sha(data)==INPUT_SHA,'Test 341 input checksum mismatch')
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        require(set(z.files)=={'processed_png','config_utf8','metadata_utf8'},'Unexpected bundle members')
        a={k:z[k] for k in z.files}
    require(all(x.ndim==1 and x.dtype==np.uint8 for x in a.values()),'Unexpected bundle arrays')
    m=json.loads(a['metadata_utf8'].tobytes())
    require(m['test']==341 and m['source_index_sha256']==SOURCE_INDEX,'Source identity mismatch')
    require(sha(a['processed_png'].tobytes())==m['processed_sha256'] and sha(a['config_utf8'].tobytes())==m['config_sha256'],'Source evidence hash mismatch')
    require(m['roi_lo']==SPEC['roi_lo'] and m['roi_hi']==SPEC['roi_hi'],'Invalid ROI')
    from PIL import Image
    with Image.open(io.BytesIO(a['processed_png'].tobytes())) as im:
        require(im.format=='PNG' and im.mode=='RGB' and im.size==(894,894),'Unexpected processed image');im.load()
    return a,m

def exact_tensor(x,spec,label):
    got=describe(host(x));require(got==spec,'Historical '+label+' mismatch');return got

def capture_field(trace,coords,attrs=None,label='material'):
    """Stream native data and hashes. Never sort or change the field on GPU."""
    lo=np.array(SPEC['roi_lo']);hi=np.array(SPEC['roi_hi']);max_roi=int(np.prod(hi-lo))
    require(coords.ndim==2 and coords.shape[1]==4 and 0<len(coords)<=30_000_000,'Unexpected field coordinate shape')
    if attrs is not None:require(tuple(attrs.shape)==(len(coords),6),'Unexpected PBR channel count')
    hc=hashlib.sha256();ha=hashlib.sha256();chunks=[];count=0;dtype=None;cdtype=None
    minima=np.full(6,np.inf);maxima=np.full(6,-np.inf);outside=np.zeros(6,dtype=np.int64);black=0
    for start in range(0,len(coords),CHUNK):
        c=host(coords[start:start+CHUNK]);require(c.dtype==np.int32 and (c[:,0]==0).all() and c[:,1:].min()>=0 and c[:,1:].max()<1536,'Invalid decoded coordinates')
        cdtype=c.dtype.str;hc.update(memoryview(c).cast('B'))
        keep=((c[:,1:]>=lo)&(c[:,1:]<hi)).all(1);ids=np.flatnonzero(keep)
        arrays=dict(row_ids=(ids+start).astype(np.int32),coords=c[ids])
        if attrs is not None:
            f=host(attrs[start:start+CHUNK]);require(f.dtype in (np.float16,np.float32) and np.isfinite(f).all(),'Invalid decoded material dtype/values')
            require(dtype is None or dtype==f.dtype.str,'Material dtype changed');dtype=f.dtype.str;ha.update(memoryview(f).cast('B'))
            minima=np.minimum(minima,f.min(0));maxima=np.maximum(maxima,f.max(0));outside+=((f<0)|(f>1)).sum(0);black+=int((f[:,:3]==0).all(1).sum())
            arrays['attrs']=f[ids]
        if not len(ids):continue
        count+=len(ids);require(count<=max_roi,'ROI row cap exceeded; no truncated capture')
        name=f'{label}-{len(chunks):03d}.npz';trace.arrays(name,**arrays)
        chunks.append(dict(name=name,rows=len(ids),source_start=start))
    require(count>0,'Empty material/shape ROI')
    out=dict(source_rows=len(coords),captured_rows=count,coords_dtype=cdtype,coords_sha256=hc.hexdigest(),chunks=chunks)
    if attrs is not None:out.update(attrs_dtype=dtype,attrs_sha256=ha.hexdigest(),channel_min=minima.tolist(),channel_max=maxima.tolist(),out_of_range_counts=outside.tolist(),exact_black_rgb_rows=black)
    return out

def gpu_experiment(engine,a,m,trace,monitor):
    import torch
    import memory_only
    if __package__:
        from . import cavity_test3 as t3,cavity_upstream as upstream,cavity_test255 as t255
        from .server import sparse_structure_attention
    else:
        import cavity_test3 as t3,cavity_upstream as upstream,cavity_test255 as t255
        from server import sparse_structure_attention
    from PIL import Image
    p=engine._pipeline;runtime=t3.runtime_provenance()
    require(all(runtime.get(k)==m['runtime'].get(k) for k in ('packages','sources')),'Historical runtime mismatch')
    hub=Path(os.environ.get('HF_HOME','/runpod-volume/hf_cache'))/'hub'
    cached={k:(hub/k/'refs/main').read_text().strip() for k in m['cached_revisions'] if (hub/k/'refs/main').is_file()}
    require(cached==m['cached_revisions'],'Historical checkpoint revision mismatch')
    require(engine.low_vram and p.low_vram and torch.get_default_dtype()==torch.float32,'Unexpected inference context')
    require({k:[s.start,s.stop] for k,s in p.pbr_attr_layout.items()}==LAYOUT,'Unexpected PBR layout')
    config=t3.Config.model_validate_json(a['config_utf8'].tobytes());windows=upstream.windows(config)
    image=Image.open(io.BytesIO(a['processed_png'].tobytes())).copy()
    times={};gates={};noise_records=[];raw_records=[]
    def start(label):
        monitor.mark(label);print('Test 341',label,flush=True);return time.monotonic()
    def end(label,t):times[label]=time.monotonic()-t
    with torch.no_grad():
        t=start('conditioning');torch.manual_seed(42)
        c512=p.get_cond([image],512);c1024=p.get_cond([image],1024)
        for res,c in ((512,c512),(1024,c1024)):
            ref=m['conditioning'][str(res)];require(set(c)==set(ref),'Conditioning keys mismatch')
            gates['cond_'+str(res)]={k:exact_tensor(c[k],ref[k],f'conditioning {res} {k}') for k in c}
        end('conditioning',t)
        t=start('sparse_structure')
        with sparse_structure_attention(p,'1536_cascade'):
            coords=p.sample_sparse_structure(c512,32,1,{})
        gates['sparse']=exact_tensor(coords,m['sparse'],'sparse coordinates');end('sparse_structure',t)
        t=start('shape_cascade');low=p.models['shape_slat_flow_model_512'];high=p.models['shape_slat_flow_model_1024'];original=p.shape_slat_sampler.sample;seen=[]
        def guard(flow,noise,*args,**kwargs):
            require(flow is (low if not seen else high) and len(seen)<2,'Unexpected shape sampler call')
            if seen:require(len(noise.coords)<=SPEC['max_high_tokens'],'High shape token cap exceeded')
            seen.append(len(noise.coords));return original(flow,noise,*args,**kwargs)
        with patch.object(p.shape_slat_sampler,'sample',guard):
            shape,res=p.sample_shape_slat_cascade(c512,c1024,low,high,512,1536,coords,{},2**31-1)
        require(res==1536 and len(seen)==2,'Strict 1536 cascade failed')
        gates['shape']={k:exact_tensor(getattr(shape,k),m['shape'][k],'shape latent '+k) for k in ('coords','feats')};end('shape_cascade',t)
        # Do not reseed between shape and texture: preserve the upstream RNG ordering.
        t=start('texture_diffusion');trace.arrays('texture-rng-before.npz',cpu=host(torch.get_rng_state()),cuda=host(torch.cuda.get_rng_state()))
        tex_flow=p.models['tex_slat_flow_model_1024'];sample=p.tex_slat_sampler.sample
        def capture_noise(flow,noise,*args,**kwargs):
            require(flow is tex_flow and not noise_records,'Unexpected texture sampler call')
            c,f=host(noise.coords),host(noise.feats);require(len(c)==len(f)==28975 and np.isfinite(f).all() and describe(c)==m['shape']['coords'],'Unexpected texture noise support')
            trace.arrays('texture-noise.npz',coords=c,feats=f);noise_records.append(dict(coords=describe(c),feats=describe(f)))
            return sample(flow,noise,*args,**kwargs)
        with patch.object(p.tex_slat_sampler,'sample',capture_noise):tex=p.sample_tex_slat(c1024,tex_flow,shape,{})
        require(len(noise_records)==1,'Texture sampler was not captured')
        c,f=host(tex.coords),host(tex.feats);require(len(c)==len(f)==28975 and np.isfinite(f).all() and describe(c)==m['shape']['coords'],'Texture latent support mismatch')
        trace.arrays('texture-latent.npz',coords=c,feats=f);tex_info=dict(coords=describe(c),feats=describe(f));del c,f,coords,c512,c1024
        end('texture_diffusion',t);gc.collect();torch.cuda.empty_cache()
        t=start('shape_decode')
        def raw_hook(mod,args,out):
            require(not raw_records and tuple(out.feats.shape)==(len(out.coords),7),'Unexpected raw shape field')
            data=upstream.subset(out.coords,1536,windows,raw=out.feats)
            hashes={k:sha(x.tobytes()) for k,x in data.items()}
            require(hashes==m['raw_field_sha'],'Historical raw field replay mismatch')
            raw_records.append(dict(historical_roi_hashes=hashes,field=capture_field(trace,out.coords,label='shape-support')))
        with memory_only.final_shape_decode():
            handle=p.models['shape_slat_decoder'].output_layer.register_forward_hook(raw_hook)
            try:meshes,subs=p.decode_shape_slat(shape,1536)
            finally:handle.remove()
        require(len(meshes)==1 and len(raw_records)==1,'Incomplete shape replay')
        mesh=meshes[0];gates['raw_mesh']={}
        for k,dtype in [('vertices','<f4'),('faces','<i4')]:
            x=getattr(mesh,k);ref=m['baseline_mesh'][k];require(list(x.shape)==ref['shape'] and t255.native_array_hash(x,dtype)==ref['sha256'],'Historical full native mesh mismatch: '+k);gates['raw_mesh'][k]=ref
        # No mesh is needed for material decoding. Retain the exact guide subdivisions.
        del mesh,meshes,shape;gc.collect();torch.cuda.empty_cache();end('shape_decode',t)
        t=start('material_decode');material=p.decode_tex_slat(tex,subs)
        material_info=capture_field(trace,material.coords,material.feats,label='material')
        material_info['ordered_coordinate_parity_with_shape']=(material_info['source_rows']==raw_records[0]['field']['source_rows'] and material_info['coords_sha256']==raw_records[0]['field']['coords_sha256'])
        del material,tex,subs;gc.collect();torch.cuda.empty_cache();end('material_decode',t)
    return dict(baseline_exact=True,gates=gates,runtime=runtime,cached_revisions=cached,times=times,texture_noise=noise_records[0],texture_latent=tex_info,shape_raw=raw_records[0],material=material_info,pbr_layout=LAYOUT,roi=dict(lo=SPEC['roi_lo'],hi=SPEC['roi_hi'],space=m['roi_space']),corrected_mesh_sha256=m['corrected_mesh_sha256'],historical_glb_sha256=m['historical_glb_sha256'],uploaded_glb_sha256=m['uploaded_glb_sha256'],limitations=['No historical texture noise/latent or PBR bytes exist for identity comparison. Replay follows upstream RNG ordering, not certified historical material byte identity.','No material extrapolation, texture bake, or corrected geometry generation.','ROI only; global field hashes/counts are recorded but not all global material values.'])

def run(worker,event,body):
    if __package__:
        from . import cavity_test3 as t3,cavity_test87 as old
    else:
        import cavity_test3 as t3,cavity_test87 as old
    require(isinstance(body,dict) and set(body)=={'schema_version','diagnostic','client_job_id','input_sha256'} and type(body['schema_version']) is int and body['schema_version']==t3.SCHEMA_VERSION and body['diagnostic']==MODE and body['input_sha256']==INPUT_SHA,'Invalid Test 341 request')
    require(all(os.getenv(k)==v for k,v in FLAGS.items()),'Test 341 endpoint flags mismatch')
    job=t3.identifier(body['client_job_id']);fp=t3.fingerprint(INPUT_SHA,dict(diagnostic=MODE,spec=SPEC))
    with worker.lock:
        store=worker.store or t3.ArtifactStore(quota_bytes=int(os.environ['SPATIALA_VOLUME_QUOTA_BYTES']))
        root=store.job(job);dest=root/'diagnostic-manifest.json'
        if dest.exists():
            result=t3.read(dest);require(result['request_fingerprint']==fp and result['diagnostic']==MODE,'Existing diagnostic differs');return result
        source=(root/'test341-input.npz').resolve();require(source.is_relative_to(root.resolve()),'Input escapes job directory');a,m=load_input(source)
        store.headroom(minimum=2*1024**3+BUDGET)
        with store.claim(job,fp,event.get('id')) as (attempt,directory):
            started=time.monotonic();common=dict(job_id=job,attempt_id=attempt,request_fingerprint=fp,diagnostic=MODE,revision=os.getenv('SPATIALA_REVISION','unknown'),input_sha256=INPUT_SHA,spec=SPEC)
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
                    trace=old.Evidence(directory/'cavity-test341');trace.remaining=BUDGET
                    result=gpu_experiment(engine,a,m,trace,monitor)
                    require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                require(monitor.report['observed_within_budget'],'Observed GPU memory exceeds budget')
                common.update(complete=True,outcome='matched_geometry_material_capture_completed')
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
    parser=argparse.ArgumentParser(description='Test 341 CPU input preflight');parser.add_argument('input',type=Path);args=parser.parse_args();a,m=load_input(args.input)
    print(json.dumps(dict(passed=True,input_sha256=INPUT_SHA,source_index_sha256=SOURCE_INDEX,roi_lo=m['roi_lo'],roi_hi=m['roi_hi'],shape=m['shape'],raw_mesh=m['baseline_mesh']),indent=2))
