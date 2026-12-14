"""Test 8: paired native cleanup of original and narrow-band remeshing."""
from __future__ import annotations

import os
import re
import time
import numpy as np

if __package__:
    from .cavity_test7b import (Reference, FLAGS as PREVIOUS_FLAGS, require, read, array_sha,
        region_metrics, compare_regions, runtime_provenance, BUDGET, CavityTrace,
        ArtifactStore, publish_json, DeviceMemory, validate_cuda, Trellis2Engine,
        SCHEMA_VERSION, fingerprint, identifier, sha256_file, validate_manifest,
        historical_gate, source_stage, compare_capture, host_pair, freeze_source,
        verify_source, face_topology, pixel_delta)
else:
    from cavity_test7b import (Reference, FLAGS as PREVIOUS_FLAGS, require, read, array_sha,
        region_metrics, compare_regions, runtime_provenance, BUDGET, CavityTrace,
        ArtifactStore, publish_json, DeviceMemory, validate_cuda, Trellis2Engine,
        SCHEMA_VERSION, fingerprint, identifier, sha256_file, validate_manifest,
        historical_gate, source_stage, compare_capture, host_pair, freeze_source,
        verify_source, face_topology, pixel_delta)

MODE = "cavity-native-cleanup-test8"
FLAGS = dict(PREVIOUS_FLAGS, SPATIALA_CAVITY_TEST7B="0", SPATIALA_CAVITY_TEST8="1")
VARIANTS = {"original": {"band":1.0,"project_back":0.0},
            "narrow": {"band":0.5,"project_back":0.0}}
CLEANUP = ("remove_duplicate_faces","repair_non_manifold_edges","remove_degenerate_faces")
FILL_LIMITS = {"small_fill":0.004,"default_fill":0.03}
STAGES = ("environment","raw_baseline","decoder_fill","initial_simplify","pre_remesh",
          "original_raw","original_final","original_dedup","original_repair","original_degenerate",
          "narrow_raw","narrow_final","narrow_dedup","narrow_repair","narrow_degenerate",
          "narrow_small_fill","narrow_default_fill")
SOURCE_TEST7B_JOB = "7570d509273a4a0c9e4c2a5287f754c9"


def identity(input_sha, params, source, index_sha):
    return fingerprint(input_sha, dict(params=params, diagnostic=MODE,
        source_job_id=source, source_index_sha256=index_sha, variants=VARIANTS,
        cleanup=CLEANUP, fill_limits=FILL_LIMITS,
        baseline_policy="strict_raw_and_decoder_fill; paired_fresh_pre_remesh_v1"))


def boundary_networks(f):
    """Exact index-edge boundaries, then connected components of boundary edges.

    Degree-2 components are candidate cycles, not a certificate of a valid
    oriented/manifold hole. Counts are not taken from the native repair API.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    f=np.asarray(f)
    require(f.ndim==2 and f.shape[1]==3 and len(f)>0 and np.all(f>=0) and
            np.max(f)<2**31,"Invalid boundary faces")
    keys=np.empty(3*len(f),np.uint64)
    for i,(a,b) in enumerate(((0,1),(1,2),(2,0))):
        x,y=f[:,a],f[:,b]
        keys[i*len(f):(i+1)*len(f)]=(np.minimum(x,y).astype(np.uint64)<<np.uint64(32))|np.maximum(x,y).astype(np.uint64)
    keys.sort()
    starts=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1]
    ends=np.r_[starts[1:],len(keys)]
    boundary=keys[starts[(ends-starts)==1]]
    del keys,starts,ends
    if not len(boundary):
        return dict(edges=0,vertices=0,components=0,degree2_components=0,irregular_vertices=0,largest_component_edges=0)
    pairs=np.column_stack((boundary>>np.uint64(32),boundary&np.uint64(0xffffffff)))
    ids,inv=np.unique(pairs.reshape(-1),return_inverse=True)
    inv=inv.reshape(-1,2)
    degree=np.bincount(inv.ravel(),minlength=len(ids))
    graph=coo_matrix((np.ones(len(inv),np.uint8),(inv[:,0],inv[:,1])),shape=(len(ids),len(ids))).tocsr()
    n,labels=connected_components(graph,directed=False)
    bad=np.bincount(labels,weights=(degree!=2),minlength=n)
    edge_counts=np.bincount(labels[inv[:,0]],minlength=n)
    return dict(edges=len(boundary),vertices=len(ids),components=int(n),
        degree2_components=int(np.sum(bad==0)),irregular_vertices=int(np.sum(degree!=2)),
        largest_component_edges=int(edge_counts.max()))


def audit_mesh(v,f):
    """Compare indexed connectivity with EXACT position welding.

    Welding is read-only analysis, never applied to the native mesh. It exposes
    coincident-index splits that can hide geometric edge defects. It is not a
    tolerance weld or a self-intersection / vertex-manifold certificate.
    """
    index=face_topology(v,f)
    index_boundary=boundary_networks(f)
    unique,inv=np.unique(v,axis=0,return_inverse=True)
    wf=inv.reshape(-1)[f].astype(np.int32,copy=False)
    welded=face_topology(unique,wf)
    welded_boundary=boundary_networks(wf)
    return dict(index=index,welded=welded,
                coincident_vertices=int(len(v)-len(unique)),
                index_boundary_networks=index_boundary,welded_boundary_networks=welded_boundary)


def screen(row,unclean,original):
    """Conservative screening only; failures are reported, not auto-repaired.

    Require zero index/welded edge defects and no duplicate/zero-area faces,
    a measurable short-USB gain over the fresh original, and no substantial
    depth/control regression against the branch's uncleaned baseline.
    Chosen diagnostic tolerances (not learned thresholds): 5 pp gain for
    both short interiors; no >2 pp recess or hit-coverage loss in any labelled
    region; <=2% pixels lost or moved >.002 in each labelled control region.
    """
    reasons=[]
    for space in ("index","welded"):
        counts=row["topology_audit"][space]
        for k in ("boundary_edges","nonmanifold_edges","winding_conflicts","zero_area_faces","duplicate_index_faces"):
            if counts[k]:
                reasons.append(space+"."+k)
    gains={}
    for view,info in row["views"].items():
        for name,metric in info["metrics"].items():
            old=unclean["views"][view]["metrics"][name]
            role=metric["role"]
            ds=[a["recessed"]-b["recessed"] for a,b in zip(metric["sensitivity"],old["sensitivity"],strict=True)]
            if role in ("interior","through") and min(ds)<-.02:
                reasons.append(view+"."+name+".recess_loss")
            if metric["no_hit"]-old["no_hit"]>.02:
                reasons.append(view+"."+name+".hit_coverage_loss")
            if role in ("rim","housing","control","pinhole"):
                d=info["vs_unclean_first_hit"][name]
                if (d["lost_hits"]+d["gained_hits"]+d["moved_over_tolerance"])/max(1,d["pixels"])>.02:
                    reasons.append(view+"."+name+".control_drift")
            if view=="usb_banks" and name in ("short_upper","short_lower"):
                before=original["views"][view]["metrics"][name]
                gains[name]=100*(metric["sensitivity"][1]["recessed"]-before["sensitivity"][1]["recessed"])
    if set(gains)!={"short_upper","short_lower"} or min(gains.values())<5:
        reasons.append("short_usb_gain_below_5pp")
    return dict(passed=not reasons,reasons=reasons,short_usb_gain_pp=gains)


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
        print("Test 8 executing",name,flush=True)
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

        def remesh(band):
            label="original" if band==1.0 else "narrow"
            v,f=fresh_source(label)
            bvh=mark(label+"_bvh",cumesh.cuBVH,v,f)
            rv,rf=mark(label+"_native_dc",cumesh.remeshing.remesh_narrow_band_dc,v,f,
                center=torch.zeros(3,device=v.device,dtype=torch.float32),
                scale=(1536+3*band)/1536,resolution=1536,band=band,project_back=0.,
                verbose=True,bvh=bvh)
            row,_=capture(label+"_raw",rv,rf,"after_remesh" if band==1.0 else None,base_maps)

            # The freshly reconstructed native result is the actual baseline.
            cm=cumesh.CuMesh()
            cm.init(rv,rf)
            del v,f,bvh,rv,rf
            clear()
            mark(label+"_simplify_native",cm.simplify,ref.params["decimation_target"],verbose=True)
            return cm

        def audited(label,cm,unclean_maps=None,history=None):
            v,f=cm.read()
            row,maps=capture(label,v,f,history,base_maps)
            monitor.mark(label+"_topology")
            hv,hf=host_pair(v,f)
            del v,f
            row["topology_audit"]=audit_mesh(hv,hf)
            if unclean_maps is not None:
                for view in ref.config.views:
                    a,b=maps[view.name]
                    old=unclean_maps[view.name]
                    info=row["views"][view.name]
                    info["vs_unclean"]=compare_regions(
                        region_metrics(*old,view,ref.config.thresholds),
                        region_metrics(a,b,view,ref.config.thresholds),ref.config.thresholds)
                    info["vs_unclean_first_hit"]={r.name:pixel_delta(old[0],a,view.masks()[r.name])
                                                  for r in view.regions}
            print("Test 8 topology",label,row["topology_audit"],flush=True)
            return row,maps

        def clean(label,cm,maps):
            for suffix,method in zip(("dedup","repair","degenerate"),CLEANUP,strict=True):
                mark(label+"_"+suffix+"_native",getattr(cm,method))
                audited(label+"_"+suffix,cm,maps)
            return cm

        # Original cleanup is the control: distinguish generic cleanup effects
        # from a problem specific to the narrower unsigned-distance band.
        original=remesh(1.)
        original_row,original_maps=audited("original_final",original,history="after_final_simplify")
        clean("original",original,original_maps)
        del original
        clear()

        narrow=remesh(.5)
        narrow_row,narrow_maps=audited("narrow_final",narrow)
        clean("narrow",narrow,narrow_maps)
        v,f=narrow.read()
        cleaned=host_pair(v,f)
        cleaned_sha=freeze_source(cleaned)
        trace.identity["pre_fill_mesh"]=cleaned_sha
        trace.identity["fill_source_digests"]={}
        del narrow,v,f
        clear()

        # Compare two fill limits independently on the SAME cleaned snapshot.
        # They are diagnostic interventions, never unconditional production steps.
        for suffix,limit in FILL_LIMITS.items():
            trace.identity["fill_source_digests"][suffix]=verify_source(cleaned,cleaned_sha)
            v,f=cuda_pair(cleaned)
            cm=cumesh.CuMesh()
            cm.init(v,f)
            del v,f
            mark("narrow_"+suffix+"_native",cm.fill_holes,max_hole_perimeter=limit)
            audited("narrow_"+suffix,cm,narrow_maps)
            del cm
            clear()
        verify_source(cleaned,cleaned_sha)

        # Report each repaired candidate relative to its own uncleaned mesh and
        # the fresh original final output. No automatic production promotion.
        candidates={}
        for row in trace.rows:
            label=row["stage"]
            if "topology_audit" not in row:
                continue
            for view in ref.config.views:
                info=row["views"][view.name]
                info["vs_original_final"]=compare_regions(
                    region_metrics(*original_maps[view.name],view,ref.config.thresholds),
                    info["metrics"],ref.config.thresholds)
            if label.startswith("narrow_") and label!="narrow_final":
                candidates[label]=screen(row,narrow_row,original_row)
        trace.identity["candidate_screens"]=candidates
        verify_source(base,base_sha)
        require(set(trace.identity["variant_source_digests"])==set(VARIANTS),
                "Missing paired source digest")
    return "matched_cleanup_comparison_completed"



def run(worker,event,body):
    """Only explicit Test 8 requests reach this route. No GLB completion."""
    require(set(body)=={"schema_version","diagnostic","client_job_id","source_job_id","source_index_sha256"}
            and body["diagnostic"]==MODE and type(body["schema_version"]) is int
            and body["schema_version"]==SCHEMA_VERSION,"Invalid Test 8 request")
    require(all(os.getenv(k)==v for k,v in FLAGS.items()),"Test 8 endpoint flags do not match")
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
            require(result["request_fingerprint"]==fp,"Existing Test 8 request differs")
            return result
        arrays=ref.preflight_arrays()
        store.headroom(minimum=2*1024**3+BUDGET)
        with store.claim(job,fp,event.get("id")) as (attempt,directory):
            import torch
            policy=validate_cuda(torch,"1536_cascade")
            require("6000 ada" in policy["name"].lower(),"Test 8 requires the same Ada architecture")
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
                    trace=CavityTrace(directory/"cavity-test8",ref.config,dict(
                        job_id=job,attempt_id=attempt,source_job_id=source,source_index_sha256=index_sha,
                        request_fingerprint=fp,revision=os.getenv("SPATIALA_REVISION","unknown"),
                        source_revision=manifest["revision"],source_params=ref.params,
                        variants=VARIANTS,cleanup=list(CLEANUP),fill_limits=FILL_LIMITS,
                        executed_stages="one raw shape decode; two native remesh passes; sequential post-simplification cleanup; paired hole-fill limits",
                        excluded_stages=["image conditioning","sparse diffusion","low shape diffusion","cascade upsampling","high shape diffusion",
                            "texture diffusion","texture decode","UV","GLB"]))
                    outcome=gpu_experiment(engine,ref,arrays,trace,monitor)
                    trace.identity["outcome"]=outcome
                    trace.identity["limitations"]=[
                        "Index repair may split vertices without changing geometry; exact-coordinate welded audit is read-only.",
                        "Exact-coordinate welding does not detect near-coincident geometry or self-intersections.",
                        "Boundary degree-two components are not necessarily valid oriented manifold hole loops.",
                        "Historical parity after decoder fill is descriptive, not gating; all branches share one fresh source.",
                        "Cleanup and filling may destroy legitimate detail; screen thresholds are diagnostic choices, not validated production criteria.",
                        "Native simplification variability is not independently measured; final meshes remain untextured.",
                        "This test cannot reopen cavities already sealed in the learned raw geometry."]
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
