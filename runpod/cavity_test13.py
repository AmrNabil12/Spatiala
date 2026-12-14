"""Test 13: exact scalar-field attribution of native DC non-manifold edges."""
from __future__ import annotations
import os
import re
import time
import numpy as np

if __package__:
    from .cavity_test9 import (Reference, FLAGS as PREVIOUS_FLAGS, require, read, array_sha,
        runtime_provenance, BUDGET, CavityTrace, ArtifactStore, publish_json, DeviceMemory,
        validate_cuda, Trellis2Engine, SCHEMA_VERSION, fingerprint, identifier, sha256_file,
        validate_manifest, historical_gate, source_stage, compare_capture, host_pair,
        freeze_source, verify_source, host_headroom, audit_requirement, full_index_audit)
    from .dc_ambiguity import (native_with_state,edge_evidence,edge_pairs,quad_support,
        field_attribution,attribution_summary)
else:
    from cavity_test9 import (Reference, FLAGS as PREVIOUS_FLAGS, require, read, array_sha,
        runtime_provenance, BUDGET, CavityTrace, ArtifactStore, publish_json, DeviceMemory,
        validate_cuda, Trellis2Engine, SCHEMA_VERSION, fingerprint, identifier, sha256_file,
        validate_manifest, historical_gate, source_stage, compare_capture, host_pair,
        freeze_source, verify_source, host_headroom, audit_requirement, full_index_audit)
    from dc_ambiguity import (native_with_state,edge_evidence,edge_pairs,quad_support,
        field_attribution,attribution_summary)

if __package__:
    from .dc_components import (unique_cells,native_cell_values,cell_components,classify_arcs,summarize)
else:
    from dc_components import (unique_cells,native_cell_values,cell_components,classify_arcs,summarize)

if __package__:
    from .dc_neighborhoods import (native_with_cells,gather_closure,SAMPLE_PER_CLASS,ROUNDING_RISK_WORLD)
else:
    from dc_neighborhoods import (native_with_cells,gather_closure,SAMPLE_PER_CLASS,ROUNDING_RISK_WORLD)

MODE="cavity-native-dc-neighborhoods-test13"
FLAGS=dict(PREVIOUS_FLAGS,SPATIALA_CAVITY_TEST9="0",SPATIALA_CAVITY_TEST10="0",SPATIALA_CAVITY_TEST11="0",SPATIALA_CAVITY_TEST13="1")
VARIANTS={"original":{"band":1.0,"project_back":0.0},"narrow":{"band":0.5,"project_back":0.0}}
STAGES=("environment","raw_baseline","decoder_fill","initial_simplify","pre_remesh","original_raw","narrow_raw")


def identity(input_sha,params,source,index_sha):
    return fingerprint(input_sha,dict(params=params,diagnostic=MODE,source_job_id=source,
        source_index_sha256=index_sha,variants=VARIANTS,attribution="complete_target_star_closure_v1", sample_per_class=SAMPLE_PER_CLASS, rounding_risk_world=ROUNDING_RISK_WORLD,
        baseline_policy="strict_raw_and_decoder_fill; paired_fresh_pre_remesh_v1"))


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
        print("Test 13 executing",name,flush=True)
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


        def remesh(band):
            label="original" if band==1.0 else "narrow"
            trace.identity["variant_source_digests"][label]=verify_source(base,base_sha)
            v,f=cuda_pair(base)
            bvh=mark(label+"_bvh",cumesh.cuBVH,v,f)
            native=cumesh.remeshing.remesh_narrow_band_dc
            (rv,rf),state=mark(label+"_native_dc",native_with_cells,native,v,f,
                center=torch.zeros(3,device=v.device,dtype=torch.float32),
                scale=(1536+3*band)/1536,resolution=1536,band=band,project_back=0.,
                verbose=True,bvh=bvh)
            del v,f,bvh
            clear()
            row,_=capture(label+"_raw",rv,rf,"after_remesh" if band==1.0 else None,base_maps)
            monitor.mark(label+"_edge_audit")
            required=audit_requirement(len(rv),len(rf))
            require(host_headroom()>=required,"Insufficient host RAM for raw edge audit")
            independent=full_index_audit(rv,rf)
            require(host_headroom()>=required,"Insufficient host RAM for edge attribution")
            evidence=edge_evidence(rf,len(rv))
            require(independent["incidence_histogram"]==evidence["histogram"] and
                    independent["nonmanifold_edges"]==len(evidence["keys"]),
                    "Independent incidence audit disagrees")
            row["full_index_audit"]=independent
            monitor.mark(label+"_quad_support")
            triangles,quads,multi=quad_support(rf,evidence["keys"],state.pop("quad_indices"))
            require(np.array_equal(triangles,evidence["incidence"]),"Quad support incidence mismatch")
            row["verified_native_quads"]=len(rf)//2
            del rf,rv
            clear()
            monitor.mark(label+"_field_attribution")
            lookup=cumesh.remeshing._C.hashmap_lookup_3d_cuda
            data=field_attribution(edge_pairs(evidence["keys"]),state,lookup,1536)
            control=field_attribution(edge_pairs(evidence["controls"]),state,lookup,1536)
            row["defect_attribution"]=attribution_summary(data,triangles,quads)
            row["regular_edge_control"]=attribution_summary(control)
            row["defect_attribution"]["same_quad_multiple_triangle_hits"]=int((multi>0).sum())
            row["defect_attribution"]["native_grid_values"]=True
            # Retain exact eight-corner stencils, not a resampled UDF.
            monitor.mark(label+"_cell_stencils")
            require(host_headroom()>=1024**3,"Insufficient host RAM for component analysis")
            cells,cell_rows=unique_cells(data)
            values=native_cell_values(cells,state,lookup,1536)
            monitor.mark(label+"_component_analysis")
            graph=cell_components(values)
            result=classify_arcs(data,cells,cell_rows,values,graph)
            row["component_feasibility"]=summarize(data,cell_rows,graph,result)
            monitor.mark(label+"_complete_neighborhoods")
            require(host_headroom()>=2*1024**3,"Insufficient host RAM for bounded closure")
            closure_report,target,stencils=gather_closure(data,state,lookup,band,cells,cell_rows,values,graph,result)
            row["neighborhood_capture"]=closure_report
            trace.arrays(label+"-target-defects.npz",**target)
            trace.arrays(label+"-closure-stencils.npz",**stencils)
            # Save full defect classification, not a second redundant full stencil archive.
            trace.arrays(label+"-population.npz",classification=result["classification"],
                         determinant=result["determinant"])
            del state,cells,cell_rows,values,graph,result,target,stencils
            clear()
            print("Test 13 neighborhood capture",label,closure_report,flush=True)
            trace.arrays(label+"-defect-edges.npz",**data,incidence=triangles,
                         distinct_quad_count=quads,multi_triangle_quad_count=multi)
            trace.arrays(label+"-regular-edge-control.npz",**control)
            print("Test 13 attribution",label,row["defect_attribution"],flush=True)
            del data,control,evidence,triangles,quads,multi
            clear()

        remesh(1.)
        remesh(.5)
        verify_source(base,base_sha)
        require(set(trace.identity["variant_source_digests"])==set(VARIANTS),
                "Missing paired source digest")
    return "matched_dc_neighborhood_capture_completed"



def run(worker,event,body):
    """Only explicit Test 13 requests reach this route. No GLB completion."""
    require(set(body)=={"schema_version","diagnostic","client_job_id","source_job_id","source_index_sha256"}
            and body["diagnostic"]==MODE and type(body["schema_version"]) is int
            and body["schema_version"]==SCHEMA_VERSION,"Invalid Test 13 request")
    require(all(os.getenv(k)==v for k,v in FLAGS.items()),"Test 13 endpoint flags do not match")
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
            require(result["request_fingerprint"]==fp,"Existing Test 13 request differs")
            return result
        arrays=ref.preflight_arrays()
        store.headroom(minimum=2*1024**3+BUDGET)
        with store.claim(job,fp,event.get("id")) as (attempt,directory):
            import torch
            policy=validate_cuda(torch,"1536_cascade")
            require("6000 ada" in policy["name"].lower(),"Test 13 requires the same Ada architecture")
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
                    trace=CavityTrace(directory/"cavity-test13",ref.config,dict(
                        job_id=job,attempt_id=attempt,source_job_id=source,source_index_sha256=index_sha,
                        request_fingerprint=fp,revision=os.getenv("SPATIALA_REVISION","unknown"),
                        source_revision=manifest["revision"],source_params=ref.params,
                        variants=VARIANTS,
                        executed_stages="one raw shape decode; two unmodified native DC passes; complete selected native four-cell star capture",
                        excluded_stages=["image conditioning","sparse diffusion","low shape diffusion","cascade upsampling","high shape diffusion",
                            "texture diffusion","texture decode","UV","GLB"]))
                    outcome=gpu_experiment(engine,ref,arrays,trace,monitor)
                    trace.identity["outcome"]=outcome
                    trace.identity["limitations"]=[
                        "Retained native tensor references can increase live memory during CPU attribution; the existing sampled 48 GB monitor is retained.",
                        "Strict alternating nonzero signs are classified separately from exact-zero corners.",
                        "Regular edge controls are deterministic subsamples, not random population estimates.",
                        "Contour cycles use consistent bilinear face pairing, not a full trilinear interior topology oracle.",
                        "Complete selected defect neighborhoods, not the global mesh; narrow nonparallel classes are coordinate-ordered deterministic samples.",
                        "All parallel, singular/unresolved and prototype rounding-risk cases are retained; zero-corner closure cells require separate treatment in CPU reconstruction.",
                        "No output mesh modification, final simplification, texture or GLB is performed.",
                        "Learned closing surfaces and surface thickening remain separate unresolved defects."]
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
