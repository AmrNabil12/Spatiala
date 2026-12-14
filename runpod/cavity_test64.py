"""Test 64: automatic full-object atlas proposals, decoder-only matched experiment.

No object-specific ROI masks or oracle seed coordinates enter the proposal rule.
Historical camera crops are used exclusively for validation/evaluation.
Depth increases and second-layer agreement are proposal cues, not semantic labels.
"""
from __future__ import annotations
import gc
import os
import time
from pathlib import Path
import numpy as np

if __package__:
    from . import cavity_test61 as prior
else:
    import cavity_test61 as prior

MODE='cavity-decoder-atlas-test64'
JOB, INDEX_SHA, GUIDE_JOB, GUIDE_INDEX = prior.JOB, prior.INDEX_SHA, prior.GUIDE_JOB, prior.GUIDE_INDEX
GuideReference, validate_manifest58 = prior.GuideReference, prior.validate_manifest58
require, array_sha, BaselineMismatch, dependencies = prior.require, prior.array_sha, prior.BaselineMismatch, prior.dependencies
FLAGS=dict(prior.FLAGS,SPATIALA_CAVITY_TEST61='0',SPATIALA_CAVITY_TEST64='1')
SPEC=dict(size=1536,span=1.5,depth_voxels=6,second_tolerance_voxels=1,
          min_pixels=4,min_views=2,radius=1,grid=96,resolution=1536,
          max_fraction=.25,tilt=.25,atlas='six_axial_plus_twelve_tilted_selection_six_orthogonal_tilt_holdout_v1')
VARIANTS=('baseline','full_guidance','atlas_multi','atlas_backing')
STAGES=['environment']+[label+'_raw' for label in VARIANTS]


def identity(input_sha,params,source,index_sha):
    return dependencies().fingerprint(input_sha,dict(params=params,diagnostic=MODE,
        source_job_id=source,source_index_sha256=index_sha,guide_job_id=GUIDE_JOB,
        guide_index_sha256=GUIDE_INDEX,proposal_spec=SPEC,variants=VARIANTS))


def validate_request(body,schema):
    require(isinstance(body,dict) and set(body)=={'schema_version','diagnostic','client_job_id','source_job_id','source_index_sha256'}
            and type(body['schema_version']) is int and body['schema_version']==schema
            and body['diagnostic']==MODE and body['source_job_id']==JOB
            and body['source_index_sha256']==INDEX_SHA and body['client_job_id'] not in (JOB,GUIDE_JOB),'Invalid Test 64 request')


def atlas_views(size=SPEC['size']):
    """Fixed canonical cube cameras, independent of object and evaluation ROIs.
    Selection: each signed axis and two shallow tilts. Holdout: orthogonal tilt.
    """
    views=[]; unit=np.eye(3)
    for axis in range(3):
        for sign in (-1,1):
            n=sign*unit[axis]; tangent=unit[(axis+1)%3]; other=unit[(axis+2)%3]
            for k,normal,held in [('axial',n,False),('tilt_neg',n-SPEC['tilt']*tangent,False),('tilt_pos',n+SPEC['tilt']*tangent,False),('holdout',n+SPEC['tilt']*other,True)]:
                forward=-normal/np.linalg.norm(normal)
                up=unit[int(np.argmin(np.abs(forward)))]
                right=np.cross(forward,up); right/=np.linalg.norm(right)
                up=np.cross(right,forward)
                matrix=np.ascontiguousarray(np.column_stack([np.stack([right*size/SPEC['span'],-up*size/SPEC['span'],forward]),[size/2,size/2,2.]]),dtype=np.float64)
                name=f'a{axis}_{"neg" if sign<0 else "pos"}_{k}'
                views.append((name,held,(matrix,size,size,.9,3.1)))
    return views


def coordinate_grid(coords):
    """Exact floor-cell mapping on occupied support; do not infer missing cells."""
    n=SPEC['grid']; xyz=np.asarray(coords)[:,1:]
    require(coords.ndim==2 and coords.shape[1]==4 and np.issubdtype(coords.dtype,np.integer)
            and np.all(coords[:,0]==0) and np.all((xyz>=0)&(xyz<n)), 'Invalid sparse coords')
    grid=np.full((n,n,n),-1,np.int32); grid[tuple(xyz.T)]=np.arange(len(coords),dtype=np.int32)
    require(int((grid>=0).sum())==len(coords),'Duplicate coords')
    return grid


def project_ids(matrix,y,x,depth,grid):
    xyz=(np.column_stack([x+.5,y+.5,depth])-matrix[:,3])@np.linalg.inv(matrix[:,:3]).T
    cells=np.floor((xyz+.5)*SPEC['grid']).astype(np.int32)
    inside=np.all((cells>=0)&(cells<SPEC['grid']),axis=1); ids=np.full(len(cells),-1,np.int32)
    ids[inside]=grid[tuple(cells[inside].T)]
    return ids


def votes_for_view(matrix,base,guide,grid,count):
    a,second=base; b,_=guide
    require(a.shape==second.shape==b.shape and a.ndim==2,'Atlas array shape mismatch')
    finite=np.isfinite(a)&np.isfinite(b); y,x=np.nonzero(finite)
    delta=(b[y,x]-a[y,x])*SPEC['resolution']; gain=delta>=SPEC['depth_voxels']; y,x=y[gain],x[gain]
    ids=project_ids(matrix,y,x,a[y,x],grid); mapped=ids>=0
    backed=np.isfinite(second[y,x])&(np.abs(second[y,x]-b[y,x])*SPEC['resolution']<=SPEC['second_tolerance_voxels'])
    all_votes=np.bincount(ids[mapped],minlength=count).astype(np.int64)
    strict_votes=np.bincount(ids[mapped&backed],minlength=count).astype(np.int64)
    # Compact replayable candidate evidence, not full raster arrays. All finite
    # >=threshold gain rows retained; unassigned entries explicitly remain -1.
    evidence=dict(y=y.astype(np.int32),x=x.astype(np.int32),base=a[y,x].copy(),second=second[y,x].copy(),guide=b[y,x].copy(),token_id=ids)
    stats=dict(paired_finite=int(finite.sum()),gain_pixels=len(ids),mapped_gain_pixels=int(mapped.sum()),
        second_agree_pixels=int(backed.sum()),mapped_second_agree_pixels=int((mapped&backed).sum()))
    return all_votes,strict_votes,evidence,stats


def select_mask(votes,coords,grid):
    require(votes.ndim==2 and votes.shape[1]==len(coords) and np.all(votes>=0),'Invalid votes')
    seeds=(votes.sum(axis=0)>=SPEC['min_pixels'])&((votes>0).sum(axis=0)>=SPEC['min_views'])
    selected=np.zeros(len(coords),bool); xyz=coords[seeds,1:].astype(np.int32); n=SPEC['grid']
    radius=SPEC['radius']
    for dx in range(-radius,radius+1):
        for dy in range(-radius,radius+1):
            for dz in range(-radius,radius+1):
                c=xyz+np.array([dx,dy,dz]); c=c[np.all((c>=0)&(c<n),axis=1)]
                ids=grid[tuple(c.T)]; selected[ids[ids>=0]]=True
    require(selected.sum()<=len(coords)*SPEC['max_fraction'],'Proposal exceeds bounded edit fraction; no broad edit')
    return seeds,selected


def intervene(label,base,guide,masks):
    require(base.shape==guide.shape and base.dtype==guide.dtype==np.float32,'Latent metadata mismatch')
    if label=='baseline': out=base.copy()
    elif label=='full_guidance': out=guide.copy()
    elif label in masks:
        out=base.copy(); out[masks[label]]=guide[masks[label]]
    else: raise ValueError('Unknown variant')
    require(np.isfinite(out).all(),'Invalid intervention')
    return out,dict(changed_tokens=int(np.any(out!=base,axis=1).sum()),sha256=array_sha(out))


def compare_atlas(base,current):
    a,b=base[0],current[0]; finite_a=np.isfinite(a); finite_b=np.isfinite(b); both=finite_a&finite_b
    delta=(b[both]-a[both])*SPEC['resolution']
    return dict(baseline_hits=int(finite_a.sum()),current_hits=int(finite_b.sum()),paired_finite=int(both.sum()),
        baseline_only=int((finite_a&~finite_b).sum()),current_only=int((~finite_a&finite_b).sum()),
        deeper_6vox=int((delta>=SPEC['depth_voxels']).sum()),shallower_6vox=int((delta<=-SPEC['depth_voxels']).sum()),
        changed_gt_1vox=int((np.abs(delta)>1).sum()),abs_delta_vox_p50_p95_p99=np.quantile(np.abs(delta),[.5,.95,.99]).tolist() if delta.size else None)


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
    base,alt=guide.base,guide.guide; coords=base['coords']; grid=coordinate_grid(coords)
    atlas=atlas_views(); trace.identity['atlas_views']=[dict(name=n,heldout=h,matrix=v[0].tolist(),size=v[1],near=v[3],far=v[4]) for n,h,v in atlas]
    masks={}; baseline_atlas={}; all_votes=[]; strict_votes=[]; reference=None
    with torch.no_grad():
        for label in VARIANTS:
            feats,intervention=intervene(label,base['feats'],alt['feats'],masks)
            monitor.mark(label+'_raw'); start=time.monotonic()
            print('Test 64 decoding',label,intervention['changed_tokens'],'changed tokens',flush=True)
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
            # Batch cameras to limit the rasterizer's simultaneous allocations.
            for j in range(0,len(atlas),6):
                chunk=atlas[j:j+6]; print('Test 64 atlas',label,j,'/',len(atlas),flush=True)
                for (name,held,view),(a,b,_,_,_) in zip(chunk,trace.raster.layers(mesh.vertices,mesh.faces,[v for _,_,v in chunk],max_local=0),strict=True):
                    if label=='baseline':
                        baseline_atlas[name]=(a,b); info=dict(baseline_hits=int(np.isfinite(a).sum()))
                    else:
                        info=compare_atlas(baseline_atlas[name],(a,b))
                        if label=='full_guidance' and not held:
                            av,sv,ev,stats=votes_for_view(view[0],baseline_atlas[name],(a,b),grid,len(coords)); all_votes.append(av); strict_votes.append(sv)
                            trace.arrays('proposal-'+name+'.npz',**ev); info.update(stats)
                    info['heldout']=held; info['depth_sha256']=array_sha(a); info['second_sha256']=array_sha(b); row['atlas'][name]=info
            if label=='full_guidance':
                av=np.stack(all_votes); sv=np.stack(strict_votes)
                seeds,masks['atlas_multi']=select_mask(av,coords,grid); backed,masks['atlas_backing']=select_mask(sv,coords,grid)
                require(np.all(~masks['atlas_backing']|masks['atlas_multi']),'Strict mask not subset')
                trace.arrays('atlas-proposals.npz',coords=coords,all_votes=av,strict_votes=sv,seeds=seeds,backed_seeds=backed,**masks)
                trace.identity['proposal_counts']=dict(multi_seeds=int(seeds.sum()),backed_seeds=int(backed.sum()),multi_tokens=int(masks['atlas_multi'].sum()),backed_tokens=int(masks['atlas_backing'].sum()))
            row['seconds']=time.monotonic()-start; trace.rows.append(row)
            del latent,mesh,meshes,subs,feats
            gc.collect(); torch.cuda.empty_cache()
    return 'paired_atlas_intervention_completed'

def run(worker,event,body):
    t3 = dependencies()
    validate_request(body,t3.SCHEMA_VERSION)
    require(all(os.getenv(k)==v for k,v in FLAGS.items()), 'Test 64 endpoint flags do not match')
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
                    trace = t3.CavityTrace(directory/'cavity-test64',ref.config,dict(
                        job_id=job,attempt_id=attempt,source_job_id=JOB,source_index_sha256=INDEX_SHA,
                        request_fingerprint=fp,revision=os.getenv('SPATIALA_REVISION','unknown'),
                        source_revision=manifest['revision'],source_params=ref.params,
                        guide_job_id=GUIDE_JOB,guide_index_sha256=GUIDE_INDEX,variants=VARIANTS,proposal_spec=SPEC,
                        executed_stages='raw decoder and fixed full-object CPU atlas only; saved latents and fixed coordinates',
                        limitations=['No semantic cavity labels or input-image visibility constraint; depth increases may be undesirable surface changes.',
                            'Projection to occupied coarse cells is an attribution proxy; unassigned hits are excluded.',
                            'Full atlas maps are summarized and hashed; only selection gain rows and historical crop maps are exported.',
                            'No diffusion, topology repair, texture or final export; no global topology validation.']))
                    try:
                        outcome = gpu_experiment(engine,ref,guide,trace,monitor)
                    except BaselineMismatch as error:
                        outcome = 'blocked_baseline'
                        trace.rows.append(dict(stage='baseline_gate',skipped=str(error)))
                    require(engine._release_vram(offload_models=True),'Worker cleanup failed')
                trace.identity['outcome'] = outcome
                report = trace.finish(STAGES)
                require(report['complete']==(outcome=='paired_atlas_intervention_completed'),'Unexpected completion state')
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
