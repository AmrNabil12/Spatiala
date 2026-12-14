"""Test 9: locate edge-incidence defects before/during native simplification."""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
import numpy as np

if __package__:
    from .cavity_test8 import (Reference, FLAGS as PREVIOUS_FLAGS, require, read, array_sha,
        region_metrics, compare_regions, runtime_provenance, BUDGET, CavityTrace,
        ArtifactStore, publish_json, DeviceMemory, validate_cuda, Trellis2Engine,
        SCHEMA_VERSION, fingerprint, identifier, sha256_file, validate_manifest,
        historical_gate, source_stage, compare_capture, host_pair, freeze_source,
        verify_source, audit_mesh)
    from .edge_audit import full_index_audit, FACE_LIMIT
else:
    from cavity_test8 import (Reference, FLAGS as PREVIOUS_FLAGS, require, read, array_sha,
        region_metrics, compare_regions, runtime_provenance, BUDGET, CavityTrace,
        ArtifactStore, publish_json, DeviceMemory, validate_cuda, Trellis2Engine,
        SCHEMA_VERSION, fingerprint, identifier, sha256_file, validate_manifest,
        historical_gate, source_stage, compare_capture, host_pair, freeze_source,
        verify_source, audit_mesh)
    from edge_audit import full_index_audit, FACE_LIMIT

MODE = "cavity-native-topology-test9"
FLAGS = dict(PREVIOUS_FLAGS, SPATIALA_CAVITY_TEST8="0", SPATIALA_CAVITY_TEST9="1")
VARIANTS = {"original": {"band":1.0,"project_back":0.0},
            "narrow": {"band":0.5,"project_back":0.0}}
MILESTONES = (16_777_216,8_000_000,4_000_000,2_000_000)
STAGES = ("environment","raw_baseline","decoder_fill","initial_simplify","pre_remesh",
          "original_raw","original_initialized","original_final",
          "narrow_raw","narrow_initialized","narrow_final")


def identity(input_sha, params, source, index_sha):
    return fingerprint(input_sha, dict(params=params, diagnostic=MODE,
        source_job_id=source, source_index_sha256=index_sha, variants=VARIANTS,
        milestones=MILESTONES, audit_version="full_index_incidence_v1",
        baseline_policy="strict_raw_and_decoder_fill; paired_fresh_pre_remesh_v1"))


def host_headroom():
    """Conservative available RAM estimate on Linux, also respect cgroup limits.

    The root files cover usual container namespaces. Also inspect the process's
    cgroup relative path when exposed. This is a pre-allocation guard, not a
    guarantee against competing processes or future allocations.
    """
    candidates=[]
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            candidates.append(int(line.split()[1])*1024)
            break
    roots={Path("/sys/fs/cgroup"),Path("/sys/fs/cgroup/memory")}
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _,controllers,path=line.split(":",2)
        if not controllers or "memory" in controllers.split(","):
            for root in (Path("/sys/fs/cgroup"),Path("/sys/fs/cgroup/memory")):
                resolved=(root/path.lstrip("/")).resolve()
                if resolved.is_relative_to(root):
                    roots.add(resolved)
    for root in roots:
        for limit_name,current_name in (("memory.max","memory.current"),
                                        ("memory.limit_in_bytes","memory.usage_in_bytes")):
            try:
                limit=(root/limit_name).read_text().strip()
                current=int((root/current_name).read_text().strip())
                if limit!="max" and int(limit)<2**60:
                    candidates.append(max(0,int(limit)-current))
            except (OSError,ValueError):
                continue
    require(bool(candidates),"Cannot establish host memory headroom")
    return min(candidates)


def audit_requirement(nv,nf):
    require(0<nf<=FACE_LIMIT and 0<nv<2**31,"Full audit face/vertex limit exceeded")
    # Sort array + CPU vertex array + chunk temporaries / concurrent readbacks.
    return 24*nf+12*nv+1024**3


def simplifier_schedule(native, observe, step_call=None, target=2_000_000):
    """Mirror pinned CuMesh.simplify default schedule without resetting thresholds.

    The exact native simplify_step API/parameters are unchanged. Extra read-only
    observations can influence scheduling, so parity with an uninstrumented run
    is descriptive rather than guaranteed. No new mesh cleanup is applied.
    """
    require(target==MILESTONES[-1],"Unexpected target")
    count=int(native.num_faces())
    require(count>0,"Empty initialized mesh")
    thresh=1e-8
    pending=set(MILESTONES)
    records=[]
    if count<=target:
        observe(0,count,[],True)
        return records
    if step_call is None:
        step_call=native.simplify_step
    while count>target:
        require(len(records)<512,"Native simplifier exceeded diagnostic iteration limit")
        start=time.monotonic()
        nv,nf=step_call(1e-2,1e-3,thresh,False)
        nv,nf=int(nv),int(nf)
        require(nv>0 and 0<nf<=count,"Unexpected native simplification counts")
        crossed=sorted([m for m in pending if nf<=m],reverse=True)
        pending.difference_update(crossed)
        record=dict(step=len(records)+1,before_faces=count,vertices=nv,faces=nf,
                    threshold=thresh,crossed_targets=crossed,
                    operator_s=time.monotonic()-start)
        records.append(record)
        if len(records)==1 or crossed or nf<=target:
            observe(len(records),nf,crossed,nf<=target)
        if nf<=target:
            break
        if (count-nf)/count<1e-2:
            thresh*=10
        require(np.isfinite(thresh),"Invalid native simplification threshold")
        count=nf
    return records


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
        print("Test 9 executing",name,flush=True)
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

        def topology(row,v,f,final=False):
            monitor.mark(row["stage"]+"_full_audit")
            needed=audit_requirement(len(v),len(f))
            available=host_headroom()
            require(available>=needed,
                    "Insufficient host RAM for full audit: available=%d required=%d"%(available,needed))
            started=time.monotonic()
            stats=full_index_audit(v,f)
            stats["nonmanifold_per_million_edges"]=1e6*stats["nonmanifold_edges"]/max(1,stats["unique_index_edges"])
            stats["boundary_per_million_edges"]=1e6*stats["boundary_edges"]/max(1,stats["unique_index_edges"])
            row["full_index_audit"]=stats
            row["host_audit_headroom_bytes"]=available
            row["host_audit_required_bytes"]=needed
            if final:
                # A separate exact-coordinate welded audit is affordable here.
                # It does not alter the mesh or certify vertex links/collisions.
                require(host_headroom()>=1024**3,"Insufficient host RAM for final welded audit")
                hv,hf=host_pair(v,f)
                row["topology_audit"]=audit_mesh(hv,hf)
                for k in ("boundary_edges","nonmanifold_edges","winding_conflicts","zero_area_faces"):
                    require(row["topology_audit"]["index"][k]==stats[k],
                            "Full/independent final topology audit disagreement: "+k)
                del hv,hf
            row["topology_audit_s"]=time.monotonic()-started
            print("Test 9 topology",row["stage"],stats,flush=True)

        topology(row,*base)
        trace.identity["simplify_steps"]={}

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

            del v,f,bvh
            clear()
            raw,_=capture(label+"_raw",rv,rf,"after_remesh" if band==1.0 else None,base_maps)
            topology(raw,rv,rf)
            cm=cumesh.CuMesh()
            mark(label+"_init_native",cm.init,rv,rf)
            del rv,rf
            clear()
            iv,iff=cm.read()
            initialized,_=capture(label+"_initialized",iv,iff,None,base_maps)
            topology(initialized,iv,iff)
            del iv,iff

            def observe(step,nf,crossed,final):
                name=label+"_final" if final else label+"_step_%04d"%step
                v,f=cm.read()
                require(len(f)==nf,"Native checkpoint count disagrees with readback")
                row,_=capture(name,v,f,"after_final_simplify" if final and band==1.0 else None,base_maps)
                row["simplification_step"]=step
                row["crossed_face_targets"]=crossed
                topology(row,v,f,final)
                del v,f

            def step_call(*args):
                monitor.mark(label+"_simplify_native")
                return cm.cu_mesh.simplify_step(*args)

            records=simplifier_schedule(cm.cu_mesh,observe,step_call,ref.params["decimation_target"])
            trace.identity["simplify_steps"][label]=records
            del cm
            clear()

        remesh(1.)
        remesh(.5)
        verify_source(base,base_sha)
        require(set(trace.identity["variant_source_digests"])==set(VARIANTS),
                "Missing paired source digest")
    return "matched_topology_localization_completed"



def run(worker,event,body):
    """Only explicit Test 9 requests reach this route. No GLB completion."""
    require(set(body)=={"schema_version","diagnostic","client_job_id","source_job_id","source_index_sha256"}
            and body["diagnostic"]==MODE and type(body["schema_version"]) is int
            and body["schema_version"]==SCHEMA_VERSION,"Invalid Test 9 request")
    require(all(os.getenv(k)==v for k,v in FLAGS.items()),"Test 9 endpoint flags do not match")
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
            require(result["request_fingerprint"]==fp,"Existing Test 9 request differs")
            return result
        arrays=ref.preflight_arrays()
        store.headroom(minimum=2*1024**3+BUDGET)
        with store.claim(job,fp,event.get("id")) as (attempt,directory):
            import torch
            policy=validate_cuda(torch,"1536_cascade")
            require("6000 ada" in policy["name"].lower(),"Test 9 requires the same Ada architecture")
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
                    trace=CavityTrace(directory/"cavity-test9",ref.config,dict(
                        job_id=job,attempt_id=attempt,source_job_id=source,source_index_sha256=index_sha,
                        request_fingerprint=fp,revision=os.getenv("SPATIALA_REVISION","unknown"),
                        source_revision=manifest["revision"],source_params=ref.params,
                        variants=VARIANTS,milestones=MILESTONES,
                        executed_stages="one raw shape decode; two native remesh passes; full indexed topology at raw/init/simplification checkpoints",
                        excluded_stages=["image conditioning","sparse diffusion","low shape diffusion","cascade upsampling","high shape diffusion",
                            "texture diffusion","texture decode","UV","GLB"]))
                    outcome=gpu_experiment(engine,ref,arrays,trace,monitor)
                    trace.identity["outcome"]=outcome
                    trace.identity["limitations"]=[
                        "Raw and intermediate counts use complete indexed geometry, not welded geometry or vertex-manifold/collision proof.",
                        "Exact-coordinate welded and duplicate-face audit is limited to final simplified meshes.",
                        "Default native simplify_step parameters and threshold progression are reproduced; extra readbacks can affect native scheduling.",
                        "The host memory check is a conservative pre-allocation guard, not an absolute guarantee.",
                        "Historical parity after decoder fill is descriptive, not gating; all branches share one fresh source.",
                        "No cleanup or production intervention is tested; this localizes defects in the downstream native geometry stages.",
                        "The learned closed cavities remain unresolved."]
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
