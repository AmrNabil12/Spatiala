"""Test 73: lossless raw mesh capture for offline analysis.

Two saved latent decodes. No automatic edits, sampling, or post-processing.
Historical crop parity is mandatory; preserve native float32 vertices and int32 faces.
"""
from __future__ import annotations
import gc
import hashlib
import io
import json
import re
import zipfile
import os
import time
from pathlib import Path
import numpy as np

if __package__:
    from . import cavity_test68 as previous
else:
    import cavity_test68 as previous

prior=previous.prior
MODE='cavity-raw-mesh-capture-test73'
JOB, INDEX_SHA, GUIDE_JOB, GUIDE_INDEX = prior.JOB, prior.INDEX_SHA, prior.GUIDE_JOB, prior.GUIDE_INDEX
GuideReference, validate_manifest58 = prior.GuideReference, prior.validate_manifest58
require, array_sha, BaselineMismatch, dependencies = prior.require, prior.array_sha, prior.BaselineMismatch, prior.dependencies
FLAGS=dict(previous.FLAGS,SPATIALA_CAVITY_TEST68='0',SPATIALA_CAVITY_TEST73='1')
# Bounded diagnostic-only increase. Original 48 GB GPU cap remains unchanged.
BUDGET=1024**3
CHUNK_ROWS=1_000_000
PART_LIMIT=96*1024**2
COUNTS={'baseline':(11925957,23647266),'full_guidance':(11940635,23660986)}
SPEC=dict(capture='ordered_native_float32_vertices_int32_faces_npz_v1',
          chunk_rows=CHUNK_ROWS,budget_bytes=BUDGET,space='upstream',selection='offline_only')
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
            and body['source_index_sha256']==INDEX_SHA and body['client_job_id'] not in (JOB,GUIDE_JOB),'Invalid Test 73 request')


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
    reference=None
    with torch.no_grad():
        for label in VARIANTS:
            feats,intervention=prior.intervene(label,base['feats'],alt['feats'],{})
            monitor.mark(label+'_raw'); start=time.monotonic()
            print('Test 73 decoding',label,intervention['changed_tokens'],'changed tokens',flush=True)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(42)
                latent=SparseTensor(torch.from_numpy(feats).to(p.device),torch.from_numpy(coords.copy()).to(p.device))
                require(t3.exact(latent.feats.detach().cpu().numpy(),feats)['exact'] and t3.exact(latent.coords.detach().cpu().numpy(),coords)['exact'],'Decoder input changed')
                with memory_only.final_shape_decode(): meshes,subs=p.decode_shape_slat(latent,1536)
            require(len(meshes)==1,'Expected one shape'); mesh=meshes[0]
            row=dict(stage=label+'_raw',intervention=intervention,vertices=len(mesh.vertices),faces=len(mesh.faces),views={})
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
            require((row['vertices'],row['faces'])==COUNTS[label], 'Test 68 raw mesh counts differ')
            row['raw_mesh']=capture_mesh(trace,label,mesh.vertices,mesh.faces)
            row['seconds']=time.monotonic()-start; trace.rows.append(row)
            del latent,mesh,meshes,subs,feats
            gc.collect(); torch.cuda.empty_cache()
    return 'paired_raw_mesh_capture_completed'

def run(worker,event,body):
    t3 = dependencies()
    validate_request(body,t3.SCHEMA_VERSION)
    require(all(os.getenv(k)==v for k,v in FLAGS.items()), 'Test 73 endpoint flags do not match')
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
        store.headroom(minimum=2*1024**3+BUDGET)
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
                    trace = t3.CavityTrace(directory/'cavity-test73',ref.config,dict(
                        job_id=job,attempt_id=attempt,source_job_id=JOB,source_index_sha256=INDEX_SHA,
                        request_fingerprint=fp,revision=os.getenv('SPATIALA_REVISION','unknown'),
                        source_revision=manifest['revision'],source_params=ref.params,
                        guide_job_id=GUIDE_JOB,guide_index_sha256=GUIDE_INDEX,variants=VARIANTS,proposal_spec=SPEC,
                        executed_stages='two saved raw latent decodes and exact ordered mesh capture; no edits',
                        limitations=['No automatic proposal or latent modification is executed; all selection is offline.',
                            'Raw mesh counts and historical crop layers are required to match; historical full mesh byte identity was not recorded.',
                            'No diffusion, topology repair, texture or final GLB export; no global topology validation.']),budget=BUDGET)
                    try:
                        outcome = gpu_experiment(engine,ref,guide,trace,monitor)
                    except BaselineMismatch as error:
                        outcome = 'blocked_baseline'
                        trace.rows.append(dict(stage='baseline_gate',skipped=str(error)))
                    require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                trace.identity['outcome'] = outcome
                report = trace.finish(STAGES)
                require(report['complete']==(outcome=='paired_raw_mesh_capture_completed'),'Unexpected completion state')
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

# Lossless export, verified streaming transfer and offline reconstruction.
def capture_mesh(trace,label,vertices,faces):
    require(label in VARIANTS,'Unexpected mesh label')
    layout={}
    nv=len(vertices)
    for key,value,dtype in (('vertices',vertices,np.dtype('<f4')),('faces',faces,np.dtype('<i4'))):
        require(len(value.shape)==2 and value.shape[1]==3 and len(value)>0,'Invalid mesh shape')
        chunks=[]; digest=hashlib.sha256()
        for start in range(0,len(value),CHUNK_ROWS):
            part=value[start:start+CHUNK_ROWS]
            if hasattr(part,'detach'):
                part=part.detach().cpu().numpy()
            part=np.ascontiguousarray(part)
            require(part.dtype==dtype and part.shape==(min(CHUNK_ROWS,len(value)-start),3),'Unexpected native mesh dtype/shape; no casting permitted')
            if key=='vertices': require(np.isfinite(part).all(),'Nonfinite vertex')
            else: require(part.min()>=0 and part.max()<nv,'Face index out of bounds')
            digest.update(memoryview(part).cast('B'))
            name=f'{label}-{key}-{len(chunks):03d}.npz'
            trace.arrays(name,data=part)
            chunks.append(dict(name=name,start=start,rows=len(part)))
        layout[key]=dict(dtype=dtype.str,shape=[len(value),3],sha256=digest.hexdigest(),chunks=chunks)
        print('Test 73 captured',label,key,len(value),'rows',flush=True)
    return layout


COMMON=('index.json','diagnostic-manifest.json','device-memory.json','job-receipt.json')

def check_index(index):
    require(isinstance(index,dict) and 0<len(index)<=512 and 'report.json' in index,'Invalid evidence index')
    for name,item in index.items():
        require(re.fullmatch(r'[a-zA-Z0-9_-]+\.(?:json|npz|png|txt)',name) and name not in COMMON,'Invalid evidence name')
        require(isinstance(item,dict) and type(item.get('bytes')) is int and 0<item['bytes']<=32*1024**2 and
                isinstance(item.get('sha256'),str) and re.fullmatch('[0-9a-f]{64}',item['sha256']),'Invalid evidence metadata')
    require(sum(i['bytes'] for i in index.values())<=BUDGET,'Evidence budget exceeded')
    return index


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''): h.update(block)
    return h.hexdigest()


def download_checked(s3,bucket,key,path,limit,sha,expected=None):
    """Atomic, bounded, resumable transfer. Never buffers the whole evidence set."""
    path=Path(path)
    if path.is_file() and path.stat().st_size<=limit and (expected is None or path.stat().st_size==expected) and file_sha(path)==sha:
        return
    temp=path.with_name(path.name+'.part'); temp.unlink(missing_ok=True)
    h=hashlib.sha256(); size=0
    try:
        with s3.get_object(Bucket=bucket,Key=key)['Body'] as body,temp.open('xb') as f:
            for block in iter(lambda:body.read(1024**2),b''):
                size+=len(block); require(size<=limit,'Download exceeds limit: '+key)
                h.update(block); f.write(block)
        require((expected is None or size==expected) and h.hexdigest()==sha,'Evidence checksum mismatch: '+key)
        os.replace(temp,path)
    finally: temp.unlink(missing_ok=True)


def package_parts(folder,receipt,output,attempt,limit=PART_LIMIT):
    """Disjoint indexed files; small identity metadata repeated in each ZIP."""
    folder=Path(folder); output=Path(output); receipt=Path(receipt)
    index=check_index(json.loads((folder/'index.json').read_bytes()))
    common={n:folder/n for n in COMMON if n!='job-receipt.json'}; common['job-receipt.json']=receipt
    overhead=sum(p.stat().st_size for p in common.values())+1024**2
    require(overhead<limit,'Part metadata exceeds limit')
    groups=[]; group=[]; used=overhead
    for n in sorted(index):
        p=folder/n; item=index[n]
        require(p.stat().st_size==item['bytes'] and file_sha(p)==item['sha256'],'Local evidence mismatch: '+n)
        size=item['bytes']+512
        require(size+overhead<=limit,'Single artifact exceeds part limit')
        if group and used+size>limit:
            groups.append(group); group=[]; used=overhead
        group.append(n); used+=size
    if group: groups.append(group)
    paths=[]
    for i,group in enumerate(groups,1):
        dest=output/f'{attempt}-test73-part{i:02d}-of{len(groups):02d}.zip'
        tmp=dest.with_suffix('.tmp'); tmp.unlink(missing_ok=True)
        try:
            with zipfile.ZipFile(tmp,'x',zipfile.ZIP_STORED) as z:
                for name,p in common.items(): z.write(p,name)
                for n in group: z.write(folder/n,n)
            require(tmp.stat().st_size<=limit,'ZIP part exceeds limit')
            os.replace(tmp,dest); paths.append(dest)
        finally: tmp.unlink(missing_ok=True)
    return paths


def reconstruct(paths,output):
    """Verify ALL split archives, then reconstruct exact arrays as disk-backed NPYs."""
    from contextlib import ExitStack
    output=Path(output)
    with ExitStack() as stack:
        archives=[stack.enter_context(zipfile.ZipFile(p)) for p in paths]
        require(bool(archives),'No archives supplied')
        meta={}
        for n in COMMON:
            for z in archives:
                require(z.namelist().count(n)==1 and z.getinfo(n).file_size<=1024**2,'Missing or oversized metadata: '+n)
                data=z.read(n)
                if n in meta: require(data==meta[n],'Mismatched archive metadata: '+n)
                else: meta[n]=data
        manifest=json.loads(meta['diagnostic-manifest.json']); receipt=json.loads(meta['job-receipt.json'])
        require(manifest.get('diagnostic')==MODE and manifest.get('status')=='diagnostic_completed' and
                manifest.get('complete') is True and manifest.get('outcome')=='paired_raw_mesh_capture_completed' and
                manifest.get('source_job_id')==JOB and manifest.get('source_index_sha256')==INDEX_SHA and
                manifest.get('guide_job_id')==GUIDE_JOB and manifest.get('guide_index_sha256')==GUIDE_INDEX and
                manifest.get('device_memory')==json.loads(meta['device-memory.json']) and
                manifest['device_memory'].get('observed_within_budget') is True,'Incomplete or invalid mesh capture')
        require(all(manifest[k]==receipt[k] for k in ('revision','request_fingerprint','diagnostic','source_job_id','source_index_sha256')) and
                manifest['job_id']==receipt['client_job_id'],'Receipt mismatch')
        require(hashlib.sha256(meta['index.json']).hexdigest()==manifest['index_sha256'],'Index checksum mismatch')
        index=check_index(json.loads(meta['index.json'])); locations={}
        for z in archives:
            require(len(z.namelist())==len(set(z.namelist())),'Duplicate ZIP member')
            for n in z.namelist():
                if n in COMMON: continue
                require(n in index and n not in locations and z.getinfo(n).file_size==index[n]['bytes'],'Unexpected, duplicate or wrong-size artifact: '+n)
                locations[n]=z
        require(set(locations)==set(index),'Incomplete archive set')
        def read(n):
            data=locations[n].read(n)
            require(len(data)==index[n]['bytes'] and hashlib.sha256(data).hexdigest()==index[n]['sha256'],'Artifact checksum mismatch: '+n)
            return data
        # All files, including historical crop evidence, verified before output creation.
        for n in index: read(n)
        report=json.loads(read('report.json'))
        require(all(report[k]==manifest[k] for k in ('job_id','attempt_id','revision','request_fingerprint','source_job_id','source_index_sha256','guide_job_id','guide_index_sha256','complete','outcome')),'Report mismatch')
        require(report['proposal_spec']==SPEC,'Unknown capture schema')
        output.mkdir(parents=True,exist_ok=False)
        used=set()
        for label in VARIANTS:
            matches=[r for r in report['stages'] if r['stage']==label+'_raw']
            require(len(matches)==1,'Missing mesh stage')
            row=matches[0]; nv,nf=COUNTS[label]
            require((row['vertices'],row['faces'])==(nv,nf),'Unexpected mesh counts')
            for key,rows,dtype in (('vertices',nv,'<f4'),('faces',nf,'<i4')):
                spec=row['raw_mesh'][key]
                require(spec['shape']==[rows,3] and spec['dtype']==dtype,'Mesh metadata mismatch')
                arr=np.lib.format.open_memmap(output/f'{label}-{key}.npy',mode='w+',dtype=dtype,shape=(rows,3))
                digest=hashlib.sha256(); start=0
                for i,chunk in enumerate(spec['chunks']):
                    n=f'{label}-{key}-{i:03d}.npz'; size=min(CHUNK_ROWS,rows-start)
                    require(size>0 and chunk==dict(name=n,start=start,rows=size) and n not in used,'Chunk order/coverage mismatch')
                    data=read(n); used.add(n)
                    # Reject unexpectedly large decompressed members before NumPy reads them.
                    with zipfile.ZipFile(io.BytesIO(data)) as inner:
                        require(inner.namelist()==['data.npy'] and inner.getinfo('data.npy').file_size<=size*12+1024,'Invalid NPZ member')
                    with np.load(io.BytesIO(data),allow_pickle=False) as z: part=z['data']
                    require(part.dtype==np.dtype(dtype) and part.shape==(size,3) and part.flags.c_contiguous,'Chunk dtype/shape mismatch')
                    if key=='vertices': require(np.isfinite(part).all(),'Nonfinite vertex')
                    else: require(part.min()>=0 and part.max()<nv,'Face index out of bounds')
                    digest.update(memoryview(part).cast('B')); arr[start:start+size]=part; start+=size
                require(start==rows and digest.hexdigest()==spec['sha256'],'Complete array checksum mismatch')
                arr.flush(); del arr
                print('Verified and reconstructed:',label,key,rows,flush=True)
        (output/'report.json').write_bytes(read('report.json'))
        (output/'config.json').write_bytes(read('config.json')) if 'config.json' in index else None
        (output/'diagnostic-manifest.json').write_bytes(meta['diagnostic-manifest.json'])
        (output/'VERIFIED').write_text('All indexed artifacts and all four mesh arrays verified.\n')
        return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Offline exact mesh reconstruction; no GPU or network')
    p.add_argument('--output',type=Path,required=True); p.add_argument('archives',type=Path,nargs='+')
    args=p.parse_args(); reconstruct(args.archives,args.output)
