"""Test 7B: one matched full-mesh decode, native remesh interventions only."""
from __future__ import annotations

import os
import re
import time
import numpy as np

if __package__:
    from .cavity_test3 import (Reference, FLAGS as PREVIOUS_FLAGS, require, read, array_sha,
        depth_comparison, region_metrics, compare_regions, runtime_provenance, windows,
        BUDGET, CavityTrace, ArtifactStore, publish_json, DeviceMemory, validate_cuda,
        Trellis2Engine, SCHEMA_VERSION, fingerprint, identifier, sha256_file, validate_manifest)
else:
    from cavity_test3 import (Reference, FLAGS as PREVIOUS_FLAGS, require, read, array_sha,
        depth_comparison, region_metrics, compare_regions, runtime_provenance, windows,
        BUDGET, CavityTrace, ArtifactStore, publish_json, DeviceMemory, validate_cuda,
        Trellis2Engine, SCHEMA_VERSION, fingerprint, identifier, sha256_file, validate_manifest)

MODE = "cavity-native-remesh-test7b"
FLAGS = dict(PREVIOUS_FLAGS, SPATIALA_CAVITY_TEST3="0", SPATIALA_CAVITY_TEST7="0",
             SPATIALA_CAVITY_TEST7B="1", SPATIALA_CAVITY_TRACE="1")
STRICT_HISTORICAL_STAGES = frozenset(("raw_baseline", "decoder_fill"))
VARIANTS = {"original": {"band":1.0,"project_back":0.0},
            "narrow": {"band":0.5,"project_back":0.0},
            "projected": {"band":1.0,"project_back":1.0},
            "bypass": {"remesh":False}}
STAGES = ("environment","raw_baseline","decoder_fill","initial_simplify","pre_remesh",
          "original_raw","original_final","projected_raw","projected_final",
          "narrow_raw","narrow_final","bypass_initial","bypass_final")


def identity(input_sha, params, source, index_sha):
    return fingerprint(input_sha, dict(params=params, diagnostic=MODE,
        source_job_id=source, source_index_sha256=index_sha, variants=VARIANTS,
        baseline_policy="strict_raw_and_decoder_fill; paired_fresh_pre_remesh_v1"))


def historical_maps(ref, stage, view):
    names=[n for n in ref.index if re.fullmatch(r"\d+-"+stage+"-"+view.name+r"\.npz",n)]
    require(len(names)==1,"Missing historical stage: "+stage+" "+view.name)
    with np.load(ref.checked(names[0]),allow_pickle=False) as z:
        return z["depth"],z["second"]


def source_stage(ref, stage):
    row=ref.stage(stage)
    maps={v.name:historical_maps(ref,stage,v) for v in ref.config.views}
    return (row["vertices"],row["faces"]),maps


def matched_maps(a,b):
    one,two=(depth_comparison(x,y) for x,y in zip(a,b,strict=True))
    return dict(first=one,second=two,exact=bool(all(np.array_equal(x,y) for x,y in zip(a,b))),
        passed=all(d["hit_mismatch"]==0 and d["pixels_over_tolerance"]==0 for d in (one,two)))


def historical_gate(row):
    """Only historical raw and decoder-fill stages must reproduce Test 2.

    Later native operators can yield different indexing and geometry. Their
    historical parity remains reported but is not a gate for paired replay.
    """
    if row["stage"] not in STRICT_HISTORICAL_STAGES:
        return True
    return row.get("historical_passed") is True


def mesh_digest(pair):
    return {k:dict(shape=list(a.shape),dtype=str(a.dtype),sha256=array_sha(a))
            for k,a in zip(("vertices","faces"),pair,strict=True)}


def freeze_source(pair):
    """Validate and freeze the complete fresh pre-remesh geometry on the host."""
    v,f=pair
    require(v.dtype==np.float32 and f.dtype==np.int32 and
            v.ndim==2 and f.ndim==2 and v.shape[1]==f.shape[1]==3 and
            len(v)>0 and len(f)>0 and np.isfinite(v).all() and
            np.all(f>=0) and np.all(f<len(v)),
            "Invalid fresh pre-remesh input")
    for a in pair:
        a.setflags(write=False)
    return mesh_digest(pair)


def verify_source(pair,expected):
    require(all(not a.flags.writeable for a in pair) and mesh_digest(pair)==expected,
            "Shared pre-remesh input was mutated")
    return expected


def face_topology(vertices,faces):
    """Whole simplified mesh, exact INDEX edge incidence and geometric zero-area screen.

    Not a welded/vertex-manifold or self-intersection certificate. Deliberately
    limited to final simplified outputs, not the 43-million-face raw remesh.
    """
    v,f=np.asarray(vertices),np.asarray(faces)
    require(v.ndim==2 and v.shape[1]==3 and f.ndim==2 and f.shape[1]==3 and
            len(f)>0 and len(f)<=8_000_000 and len(v)<2**31 and
            np.issubdtype(f.dtype,np.integer) and np.all(f>=0) and np.all(f<len(v)) and
            np.isfinite(v).all(),"Invalid or oversized final mesh")
    encoded=np.empty(3*len(f),np.uint64)
    for i,(a,b) in enumerate(((0,1),(1,2),(2,0))):
        x,y=f[:,a],f[:,b]
        lo,hi=np.minimum(x,y).astype(np.uint64),np.maximum(x,y).astype(np.uint64)
        encoded[i*len(f):(i+1)*len(f)]=((lo<<np.uint64(32))|hi)*np.uint64(2)+(x>y)
    encoded.sort()
    keys=encoded>>np.uint64(1)
    starts=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1]
    ends=np.r_[starts[1:],len(keys)]
    counts=ends-starts
    pairs=counts==2
    winding=int(np.sum((encoded[starts[pairs]]&1)==(encoded[ends[pairs]-1]&1)))
    del encoded,keys,starts,ends
    zero=0
    for start in range(0,len(f),262144):
        a,b,c=v[f[start:start+262144]].astype(np.float64).transpose(1,0,2)
        zero+=int(np.sum(np.all(np.cross(b-a,c-a)==0,axis=1)))
    duplicate=int(len(f)-len(np.unique(np.sort(f,axis=1),axis=0)))
    return dict(vertices=len(v),faces=len(f),unique_index_edges=len(counts),
                boundary_edges=int(np.sum(counts==1)),nonmanifold_edges=int(np.sum(counts>2)),
                winding_conflicts=winding,zero_area_faces=zero,duplicate_index_faces=duplicate)


def pixel_delta(a,b,mask,tol=.002):
    ah,bh=np.isfinite(a),np.isfinite(b)
    common=mask&ah&bh
    return dict(pixels=int(mask.sum()),lost_hits=int((mask&ah&~bh).sum()),
                gained_hits=int((mask&~ah&bh).sum()),
                moved_over_tolerance=int((np.abs(a[common]-b[common])>tol).sum()),
                tolerance=tol)


def compare_capture(trace, ref, name, v, f, reference=None, baseline=None, final=False):
    """Read-only CPU rasterization of every triangle of the complete mesh."""
    start=time.monotonic()
    row=dict(stage=name,vertices=len(v),faces=len(f),views={})
    maps={}
    for view,(a,b,_,_,total) in zip(ref.config.views,trace.raster.layers(
            v,f,windows(ref.config),max_local=0),strict=True):
        metrics=region_metrics(a,b,view,ref.config.thresholds)
        info=dict(metrics=metrics,triangles_in_clip=total)
        if reference is not None:
            old=reference[1][view.name]
            info["historical_parity"]=matched_maps(old,(a,b))
            info["historical_region_changes"]=compare_regions(
                region_metrics(*old,view,ref.config.thresholds),metrics,ref.config.thresholds)
        if baseline is not None:
            old=baseline[view.name]
            info["changes"]=compare_regions(region_metrics(*old,view,ref.config.thresholds),
                                            metrics,ref.config.thresholds)
            masks=view.masks()
            info["first_hit_changes"]={r.name:pixel_delta(old[0],a,masks[r.name])
                                       for r in view.regions}
        row["views"][view.name]=info
        maps[view.name]=(a,b)
        trace.arrays(name+"-"+view.name+".npz",depth=a,second=b)
    if reference is not None:
        row["historical_counts_match"]=(len(v),len(f))==reference[0]
        row["historical_counts_delta"]=dict(vertices=len(v)-reference[0][0],faces=len(f)-reference[0][1])
        row["historical_passed"]=row["historical_counts_match"] and all(
            x["historical_parity"]["passed"] for x in row["views"].values())
        row["historical_parity_required"]=name in STRICT_HISTORICAL_STAGES
        row["historical_gate_passed"]=historical_gate(row)
    if final:
        row["whole_mesh_index_topology"]=face_topology(v.detach().cpu().numpy(),f.detach().cpu().numpy())
    row["capture_s"]=time.monotonic()-start
    trace.rows.append(row)
    print("Test 7B",name,len(v),len(f),"historical parity",row.get("historical_passed"),flush=True)
    return row,maps


def host_pair(v,f):
    return (v.detach().cpu().contiguous().numpy().copy(),
            f.detach().cpu().contiguous().numpy().copy())


def projected_copy(vertices,source_v,source_f,bvh,batch=262144):
    """Same pinned CuMesh projection formula, bounded independent BVH queries.

    Reuse the identical baseline triangle connectivity; batch size changes
    only query grouping, not the projection expression. Does not rerun DC.
    """
    import torch
    require(batch>0,"Invalid projection batch")
    host=np.empty((len(vertices),3),np.float32)
    for start in range(0,len(vertices),batch):
        v=vertices[start:start+batch]
        _,face_id,uvw=bvh.unsigned_distance(v,return_uvw=True)
        face_id=face_id.long().reshape(-1)
        require(tuple(uvw.shape)==(len(v),3) and len(face_id)==len(v)
                and bool((face_id>=0).all()) and bool((face_id<len(source_f)).all())
                and bool(torch.isfinite(uvw).all()),"Invalid BVH projection")
        nearest=(source_v[source_f[face_id]]*uvw.unsqueeze(-1)).sum(dim=1)
        out=v-1.0*(v-nearest)
        require(bool(torch.isfinite(out).all()),"Nonfinite projection")
        host[start:start+len(v)]=out.detach().cpu().numpy()
    return host


def gpu_experiment(engine,ref,arrays,trace,monitor):
    import torch
    import cumesh
    import memory_only
    from trellis2.modules.sparse import SparseTensor
    p=engine._pipeline
    _,high,_=arrays
    old_env=ref.stage("environment")
    current=runtime_provenance()
    from pathlib import Path
    hub=Path(os.environ.get("HF_HOME","/runpod-volume/hf_cache"))/"hub"
    cached={k:(hub/k/"refs/main").read_text().strip() for k in old_env.get("cached_revisions",{})
            if (hub/k/"refs/main").is_file()}
    matched=all(current.get(k)==old_env.get(k) for k in ("packages","sources")) and cached==old_env.get("cached_revisions",{})
    trace.rows.append(dict(stage="environment",gpu=engine.gpu_name,low_vram=engine.low_vram,
        runtime=current,cached_revisions=cached,matched=matched))
    if not matched or not engine.low_vram:
        return "blocked_runtime_provenance"
    require(ref.params["remesh"] and ref.params["remesh_band"]==1.0 and
            ref.params["remesh_project"]==0.0 and ref.params["decimation_target"]==2000000,
            "Unexpected historical export parameters")
    old_remesh=ref.stage("before_remesh")
    require(old_remesh["resolution"]==1536 and old_remesh["band"]==1.0
            and old_remesh["project_back"]==0.0 and old_remesh["scale"]==(1536+3)/1536,
            "Unexpected historical native remesh parameters")

    def mark(name,fn,*a,**kw):
        monitor.mark(name)
        print("Test 7B executing",name,flush=True)
        torch.cuda.synchronize()
        started=time.monotonic()
        result=fn(*a,**kw)
        torch.cuda.synchronize()
        trace.identity.setdefault("operator_seconds",{})[name]=time.monotonic()-started
        return result

    def capture(name,v,f,history=None,base=None,final=False):
        monitor.mark(name+"_evidence")
        return compare_capture(trace,ref,name,v,f,
            source_stage(ref,history) if history else None,base,final)

    # The source tensors must be fresh CUDA allocations, including after model offload.
    def cuda_pair(pair):
        return tuple(torch.tensor(a,device="cuda:0") for a in pair)

    def clear():
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    with torch.no_grad():
        latent=SparseTensor(torch.from_numpy(high["feats"]).to(p.device),
                            torch.from_numpy(high["coords"]).to(p.device))
        def decode():
            with memory_only.final_shape_decode():
                return p.decode_shape_slat(latent,1536)
        meshes,subs=mark("decode_once",decode)
        require(len(meshes)==1,"Expected one shape")
        mesh=meshes[0]
        del latent,subs,meshes
        clear()
        raw,_=capture("raw_baseline",mesh.vertices,mesh.faces,"raw_dual_grid")
        if not historical_gate(raw):
            return "blocked_raw_baseline"
        mark("decoder_fill_native",mesh.fill_holes)
        filled,_=capture("decoder_fill",mesh.vertices,mesh.faces,"after_decoder_fill")
        if not historical_gate(filled):
            return "blocked_decoder_fill_baseline"
        mark("initial_simplify_native",mesh.simplify,16_777_216)
        capture("initial_simplify",mesh.vertices,mesh.faces,"after_initial_simplify")
        cu=cumesh.CuMesh()
        cu.init(mesh.vertices.cuda(),mesh.faces.cuda())
        del mesh
        mark("export_fill_native",cu.fill_holes,max_hole_perimeter=3e-2)
        v,f=cu.read()
        row,base_maps=capture("pre_remesh",v,f,"before_remesh")
        base=host_pair(v,f)
        base_sha=freeze_source(base)
        trace.identity["matched_pre_remesh_mesh"]=base_sha
        trace.identity["historical_pre_remesh_passed"]=row["historical_passed"]
        trace.identity["baseline_policy"]="strict raw and decoder fill; immutable fresh paired pre-remesh source"
        trace.identity["variant_source_digests"]={}
        del cu,v,f
        require(engine._release_vram(offload_models=True),"Could not release decoder memory")
        clear()

        def fresh_source(label):
            digest=verify_source(base,base_sha)
            trace.identity["variant_source_digests"][label]=digest
            return cuda_pair(base)

        def remesh(band,project=False):
            label="original" if band==1.0 else "narrow"
            v,f=fresh_source(label)
            bvh=mark(label+"_bvh",cumesh.cuBVH,v,f)
            rv,rf=mark(label+"_native_dc",cumesh.remeshing.remesh_narrow_band_dc,v,f,
                center=torch.zeros(3,device=v.device,dtype=torch.float32),
                scale=(1536+3*band)/1536,resolution=1536,band=band,project_back=0.,
                verbose=True,bvh=bvh)
            row,_=capture(label+"_raw",rv,rf,"after_remesh" if band==1.0 else None,base_maps)
            # Historical remeshing is descriptive only. The original run on
            # this fresh input is the causal comparator for the alternatives.
            projected=None
            if project:
                pv=mark("project_baseline_vertices",projected_copy,rv,v,f,bvh)
                projected=(pv,rf.detach().cpu().contiguous().numpy().copy())
                trace.identity["variant_source_digests"]["projected"]=verify_source(base,base_sha)
                trace.identity["projection_raw_connectivity_sha256"]=array_sha(projected[1])
            native=host_pair(rv,rf)
            del v,f,bvh,rv,rf
            clear()
            return native,projected

        def final_simplify(name,pair,history=None):
            v,f=cuda_pair(pair)
            cm=cumesh.CuMesh()
            cm.init(v,f)
            del v,f
            mark(name+"_simplify_native",cm.simplify,ref.params["decimation_target"],verbose=True)
            v,f=cm.read()
            row,maps=capture(name+"_final",v,f,history,base_maps,final=True)
            del cm,v,f
            clear()
            return row,maps

        original,projected=remesh(1.,project=True)
        require(array_sha(original[1])==trace.identity["projection_raw_connectivity_sha256"],
                "Projection does not share the original raw remesh connectivity")
        clear()
        baseline_final,baseline_maps=final_simplify("original",original,"after_final_simplify")
        del original
        # The projection branch uses exactly the baseline connectivity.
        pv,pf=cuda_pair(projected)
        capture("projected_raw",pv,pf,None,base_maps)
        del pv,pf
        clear()
        final_simplify("projected",projected)
        del projected
        clear()

        narrow,_=remesh(.5)
        clear()
        final_simplify("narrow",narrow)
        del narrow
        clear()

        # Exact pre-UV no-remesh branch of the pinned o_voxel exporter, starting
        # from the same filled source rather than running a second generation.
        v,f=fresh_source("bypass")
        cm=cumesh.CuMesh()
        cm.init(v,f)
        del v,f
        def cleanup():
            cm.remove_duplicate_faces()
            cm.repair_non_manifold_edges()
            cm.remove_small_connected_components(1e-5)
            cm.fill_holes(max_hole_perimeter=3e-2)
        mark("bypass_initial_simplify",cm.simplify,ref.params["decimation_target"]*3,verbose=True)
        mark("bypass_initial_cleanup",cleanup)
        v,f=cm.read()
        capture("bypass_initial",v,f,None,base_maps)
        del v,f
        mark("bypass_final_simplify",cm.simplify,ref.params["decimation_target"],verbose=True)
        mark("bypass_final_cleanup",cleanup)
        mark("bypass_orientations",cm.unify_face_orientations)
        v,f=cm.read()
        capture("bypass_final",v,f,None,base_maps,final=True)
        del v,f,cm
        clear()

        # Distinguish the effect of alternatives relative to the original
        # final simplifier from their effect relative to pre-remesh input.
        for label in ("projected_final","narrow_final","bypass_final"):
            row=next(r for r in trace.rows if r["stage"]==label)
            for view in ref.config.views:
                with np.load(trace.directory/(label+"-"+view.name+".npz"),allow_pickle=False) as z:
                    a,b=z["depth"],z["second"]
                row["views"][view.name]["vs_original_final"]=compare_regions(
                    region_metrics(*baseline_maps[view.name],view,ref.config.thresholds),
                    region_metrics(a,b,view,ref.config.thresholds),ref.config.thresholds)
        verify_source(base,base_sha)
        require(set(trace.identity["variant_source_digests"])==set(VARIANTS),
                "Missing paired source digest")
    return "matched_remesh_comparison_completed"



def run(worker,event,body):
    """Only explicit Test 7B requests reach this route. No GLB completion."""
    require(set(body)=={"schema_version","diagnostic","client_job_id","source_job_id","source_index_sha256"}
            and body["diagnostic"]==MODE and type(body["schema_version"]) is int
            and body["schema_version"]==SCHEMA_VERSION,"Invalid Test 7B request")
    require(all(os.getenv(k)==v for k,v in FLAGS.items()),"Test 7B endpoint flags do not match")
    job,source=identifier(body["client_job_id"]),identifier(body["source_job_id"])
    index_sha=body["source_index_sha256"]
    require(job!=source and isinstance(index_sha,str) and re.fullmatch("[0-9a-f]{64}",index_sha),
            "Invalid source identity")
    with worker.lock:
        store=worker.store or ArtifactStore(quota_bytes=int(os.environ["SPATIALA_VOLUME_QUOTA_BYTES"]))
        src=store.job(source)
        manifest=read(src/"manifest.json")
        require(manifest["job_id"]==source,"Source manifest job mismatch")
        validate_manifest(manifest,source,manifest["request_fingerprint"])
        folder=(store.root/manifest["profile_prefix"]).resolve()
        require(folder.is_relative_to(src.resolve()),"Invalid source profile path")
        ref=Reference(folder,manifest,index_sha)
        require(sha256_file(src/"input.png")==ref.input_sha,"Staged source input differs")
        fp=identity(ref.input_sha,ref.params,source,index_sha)
        dest=store.job(job)/"diagnostic-manifest.json"
        if dest.exists():
            result=read(dest)
            require(result["request_fingerprint"]==fp,"Existing Test 7B request differs")
            return result
        arrays=ref.preflight_arrays()
        store.headroom(minimum=2*1024**3+BUDGET)
        with store.claim(job,fp,event.get("id")) as (attempt,directory):
            import torch
            policy=validate_cuda(torch,"1536_cascade")
            require("6000 ada" in policy["name"].lower(),"Test 7B requires the same Ada architecture")
            started=time.monotonic()
            monitor=DeviceMemory(directory/"device-memory.json",torch.cuda,budget_bytes=policy["budget_bytes"])
            try:
                with monitor:
                    monitor.mark("loading_weights")
                    if worker.engine is None:
                        worker.engine=Trellis2Engine()
                    engine=worker.engine
                    if engine.status!="ready":
                        engine._load_worker()
                    require(engine.status=="ready","Model initialization failed")
                    trace=CavityTrace(directory/"cavity-test7b",ref.config,dict(
                        job_id=job,attempt_id=attempt,source_job_id=source,source_index_sha256=index_sha,
                        request_fingerprint=fp,revision=os.getenv("SPATIALA_REVISION","unknown"),
                        source_revision=manifest["revision"],source_params=ref.params,
                        variants=VARIANTS,
                        executed_stages="one raw shape decode; native geometry preparation; remeshing alternatives and final cleanup",
                        excluded_stages=["image conditioning","sparse diffusion","low shape diffusion","cascade upsampling","high shape diffusion",
                            "texture diffusion","texture decode","UV","GLB"]))
                    outcome=gpu_experiment(engine,ref,arrays,trace,monitor)
                    trace.identity["outcome"]=outcome
                    trace.identity["limitations"]=[
                        "Projection reuses the original DC connectivity and batches the pinned nearest-point formula; it is not a second native DC call.",
                        "A narrower unsigned-distance band can lose surfaces or create thin shells.",
                        "Whole-mesh index edge incidence is not a welded vertex-manifold or self-intersection certificate.",
                        "Historical parity after decoder fill is descriptive, not a gate; all branches share one fresh source.",
                        "Final meshes are pre-UV and untextured; native simplification may not reproduce its historical output exactly.",
                        "This comparison cannot repair the cavities already closed in the learned raw geometry."]
                    report=trace.finish(STAGES)
                    require(engine._release_vram(offload_models=True),"Worker cleanup failed")
                store.headroom()
                result=dict(schema_version=SCHEMA_VERSION,status="diagnostic_completed",diagnostic=MODE,
                    outcome=outcome,complete=report["complete"],job_id=job,attempt_id=attempt,
                    source_job_id=source,source_index_sha256=index_sha,request_fingerprint=fp,
                    revision=os.getenv("SPATIALA_REVISION","unknown"),
                    profile_prefix=trace.directory.relative_to(store.root).as_posix()+"/",
                    index_sha256=sha256_file(trace.directory/"index.json"),
                    seconds=time.monotonic()-started,device_memory=monitor.report)
                publish_json(dest,result)
                return result
            except Exception as error:
                if worker.engine is not None:
                    try:
                        worker.engine._release_vram(offload_models=True)
                    except Exception:
                        pass
                    worker.engine=None
                publish_json(store.job(job)/"status.json",dict(status="FAILED",job_id=job,
                    attempt_id=attempt,request_fingerprint=fp,error=str(error)[:2000]))
                raise
