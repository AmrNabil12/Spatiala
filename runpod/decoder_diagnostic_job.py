"""Explicit, opt-in shape diagnostic queue action; never publishes a fake GLB."""
from __future__ import annotations
from contextlib import ExitStack
import hashlib
import json
import logging
import os
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np

if __package__:
    from .artifact_store import ArtifactStore,publish_json
    from .device_memory import DeviceMemory
    from .gpu_policy import validate_cuda
    from .server import GenerationParams,Trellis2Engine,_decode_uploaded_image,_is_oom_like
    from .memory_probe import profile_job
    from .decoder_evidence import Evidence,verify_index,digest,file_hash
    from .geometry_fingerprint import fingerprint_value
    from pipeline.job_protocol import SCHEMA_VERSION,identifier,fingerprint,sha256_file
else:
    from artifact_store import ArtifactStore,publish_json
    from device_memory import DeviceMemory
    from gpu_policy import validate_cuda
    from server import GenerationParams,Trellis2Engine,_decode_uploaded_image,_is_oom_like
    from memory_probe import profile_job
    from decoder_evidence import Evidence,verify_index,digest,file_hash
    from geometry_fingerprint import fingerprint_value
    from job_protocol import SCHEMA_VERSION,identifier,fingerprint,sha256_file

LOG=logging.getLogger(__name__)


def validate_request(body):
    if set(body)!={"diagnostic","schema_version","client_job_id","source_job_id","input_sha256","params"}:
        raise ValueError("Invalid diagnostic request fields")
    if body["diagnostic"] not in ("capture-shape","replay-shape","capture-sparse") or type(body["schema_version"]) is not int or body["schema_version"]!=SCHEMA_VERSION:
        raise ValueError("Unsupported diagnostic request")
    job,source=identifier(body["client_job_id"]),identifier(body["source_job_id"])
    if job==source: raise ValueError("Use a new diagnostic job ID")
    params=GenerationParams.model_validate(body["params"])
    if params.pipeline_type!="1536_cascade":
        raise ValueError("Diagnostic is scoped to the established 48GB cascade")
    fp=fingerprint(body["input_sha256"],dict(params=params.model_dump(),diagnostic=body["diagnostic"],source_job_id=source))
    return job,source,params,fp


def previous_reference(store,source_job,manifest):
    """Previous fingerprints are a reference, not a production quality gate."""
    if not manifest.get("profile_prefix"): return {}
    profile=(store.root/manifest["profile_prefix"]).resolve()
    if not profile.is_relative_to(source_job.resolve()):
        raise ValueError("Reference profile escapes source job")
    path=profile/"events.jsonl"
    if not path.is_file(): return {}
    result={}
    with path.open() as stream:
        for line in stream:
            event=json.loads(line)
            if event.get("event")=="geometry_fingerprint":
                if event.get("stage") in ("cascade_result","trellis2.models.sc_vaes.fdg_vae.flexible_dual_grid_to_mesh"):
                    result[event["stage"]]=event["value"]
    return result


def weight_provenance(p,evidence):
    # Read actual loaded bytes. Aggregate all geometry model state; preserve
    # per-tensor decoder hashes for locating a checkpoint mismatch.
    for name,model in p.models.items():
        if not (name.startswith("shape_slat") or name.startswith("sparse_structure")):
            continue
        records={k:fingerprint_value(v) for k,v in sorted(model.state_dict().items())}
        h=hashlib.sha256(json.dumps(records,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        evidence.record("model-weights",model=name,sha256=h,
                        parameters=records if name=="shape_slat_decoder" else None)


def cache_provenance(evidence,label):
    path=Path(os.getenv("FLEX_GEMM_AUTOTUNE_CACHE_PATH") or "/runpod-volume/flex_gemm_autotune_cache.json")
    evidence.record(label,exists=path.is_file(),sha256=file_hash(path) if path.is_file() else None)


def shape_diagnosis(engine,probe,image,params,source_checkpoint=None,reference=None):
    import torch
    from trellis2.modules.sparse import SparseTensor
    import memory_only
    p=engine._pipeline
    evidence=Evidence(probe.directory,params.model_dump())
    probe.evidence=evidence
    weight_provenance(p,evidence)
    cache_provenance(evidence,"autotune-before")
    evidence.record("numerical-settings",tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                    tf32_cudnn=torch.backends.cudnn.allow_tf32,
                    matmul_precision=torch.get_float32_matmul_precision(),
                    deterministic=torch.are_deterministic_algorithms_enabled())
    def decode(shape,res):
        with memory_only.final_shape_decode():
            return p.decode_shape_slat(shape,res)
    with ExitStack() as stack, torch.no_grad():
        offload,restore=memory_only.offload_residual,memory_only.restore_residual
        def observe_offload(x):
            result=offload(x)
            evidence.residual_offload(*result)
            return result
        def observe_restore(x,device):
            result=restore(x,device)
            evidence.residual_restore(result,device)
            return result
        stack.enter_context(patch.object(memory_only,"offload_residual",observe_offload))
        stack.enter_context(patch.object(memory_only,"restore_residual",observe_restore))
        if source_checkpoint is None:
            # Keep original sampling and texture-latent/shared-cache context.
            # Only replace the terminal boundary for this explicit diagnostic.
            def shape_boundary(shape_slat,tex_slat,res):
                evidence.record("decode-boundary",resolution=int(res),rng_cpu_sha256=digest(torch.get_rng_state()))
                meshes,subs=decode(shape_slat,res)
                return meshes
            stack.enter_context(patch.object(p,"decode_latent",shape_boundary))
            meshes=probe.call("pipeline.run",p.run,image,seed=params.seed,
                        preprocess_image=params.preprocess_image,pipeline_type=params.pipeline_type)
        else:
            src=verify_index(source_checkpoint)
            with np.load(source_checkpoint/"shape-latent.npz",allow_pickle=False) as z:
                c,f=z["coords"],z["feats"]
            res=int(src["decoded_resolution"])
            if c.dtype!=np.int32 or f.dtype!=np.float32 or c.shape!=(len(f),4) or f.ndim!=2:
                raise ValueError("Unsupported latent checkpoint")
            evidence.resolution=res
            shape=SparseTensor(torch.from_numpy(f).to(p.device),torch.from_numpy(c).to(p.device))
            evidence.sparse("shape-latent",shape,resolution=res)
            meshes,subs=decode(shape,res)
        raw=fingerprint_value(meshes)
        evidence.record("raw-shape",fingerprint=raw)
        cache_provenance(evidence,"autotune-after")
        names={e["name"] for e in evidence.entries}
        required={"shape-latent","shape-final-coords","raw-seven-channel-roi",
                    "raw-shape","model-weights"}|{f"shape-subdivision-{i}" for i in range(4)}
        if source_checkpoint is None:
            required|={"conditioning-0","conditioning-1","sparse-structure","cascade-low-latent",
                       "cascade-upsample-coords","cascade-quantized-coords","texture-latent"}
            required|={f"cascade-subdivision-{i}" for i in range(4)}
            if params.preprocess_image: required.add("processed-image")
        if not required<=names or evidence.conv_count==0:
            raise RuntimeError("Incomplete capture: "+str(sorted(required-names)))
        if not (probe.directory/"dual-grid-roi"/"converter-input-output.npz").is_file() or not (probe.directory/"geometry-depth"/"01_raw_dual_grid.npz").is_file():
            raise RuntimeError("Required raw geometry evidence missing")
        result=dict(decoded_resolution=evidence.resolution,raw_shape=raw,
                    evidence_bytes=evidence.bytes,conv_samples=evidence.conv_count,norm_samples=evidence.norm_count)
        if source_checkpoint is not None:
            old=next(e["fingerprint"] for e in src["entries"] if e["name"]=="raw-shape")
            result["raw_shape_matches_capture"]=raw==old
        elif reference:
            key="trellis2.models.sc_vaes.fdg_vae.flexible_dual_grid_to_mesh"
            if key in reference and len(raw)==1:
                result["raw_shape_matches_previous"]=reference[key]==[raw[0]["vertices"],raw[0]["faces"]]
            prior=reference.get("cascade_result")
            if prior:
                with np.load(evidence.root/"shape-latent.npz",allow_pickle=False) as z:
                    result["shape_latent_matches_previous"]=(evidence.resolution==prior[1]
                        and digest(z["coords"])==prior[0]["coords"]["sha256"]
                        and digest(z["feats"])==prior[0]["feats"]["sha256"])
        evidence.record("reference-comparison",**{k:v for k,v in result.items() if "matches" in k})
        del meshes
        if source_checkpoint is not None: del subs,shape
        return result


def sparse_experiment(engine, directory, image, params):
    """Opt-in early-stage experiment. Never reaches shape sampling or mesh export."""
    import torch
    import torch.nn.functional as F
    from trellis2.modules.attention import config as attention
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from importlib.metadata import version, PackageNotFoundError
    try: flash_version = version("flash_attn")
    except PackageNotFoundError: flash_version = "unknown"

    p = engine._pipeline
    out = directory / "sparse-experiment"
    out.mkdir(exist_ok=False)
    expected_weights = {
        "sparse_structure_flow_model": "b135555065cb7056f4c766995269532160c70c7782e486f8a9dc0b807974b1fb",
        "sparse_structure_decoder": "6e0ebdd0d32f5b17c5645f46b3cc005c84b36134158c07d1323e37465a3d273c",
    }
    expected_coords = "35f652a59ef5f00fec118338eca7afb805931f71ea7911d144d3268d08a073b0"
    expected_cond = {"cond": "4447ccbf8107308cafa45d7736be719ef06734a0b73d61234de926ce8e2f4800",
                     "neg_cond": "558257766e1da93e1d5c921c5a72f7ae37f7ccbbefc7aa313f3b464ab51120b3"}
    flow = p.models["sparse_structure_flow_model"]
    decoder = p.models["sparse_structure_decoder"]
    sampler = p.sparse_structure_sampler
    original_sample = sampler.sample
    original_sparse = p.sample_sparse_structure
    original_cond = p.get_cond
    original_backend = attention.BACKEND
    report = dict(status="starting", historical_job="e7941fa655494b1b99a3d53945eab3b4",
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(), backend=original_backend,
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  flash_attn=flash_version,
                  tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                  tf32_cudnn=torch.backends.cudnn.allow_tf32,
                  matmul_precision=torch.get_float32_matmul_precision(),
                  deterministic=torch.are_deterministic_algorithms_enabled(),
                  cudnn_benchmark=torch.backends.cudnn.benchmark,
                  cudnn_deterministic=torch.backends.cudnn.deterministic,
                  sdpa_variant="math-only", runs={}, comparisons={}, weights={})
    def save():
        publish_json(out / "report.json", report)
    def host(t):
        return t.detach().cpu().contiguous().clone()
    def arr(t):
        return host(t).numpy()
    def coords_from(logits):
        if tuple(logits.shape) != (1, 1, 64, 64, 64) or not torch.isfinite(logits).all():
            raise RuntimeError("Unexpected or nonfinite occupancy logits")
        pooled = F.max_pool3d(logits.float(), 2, 2, 0)
        coords = torch.argwhere(F.max_pool3d((logits > 0).float(), 2, 2, 0) > .5)[:, [0,2,3,4]].int()
        return coords, pooled
    def history(result, data):
        if len(result.pred_x_t) != 12 or len(result.pred_x_0) != 12:
            raise RuntimeError("Expected 12 sampler steps")
        for i, (xt, x0) in enumerate(zip(result.pred_x_t, result.pred_x_0), 1):
            data[f"step_{i:02d}_xt"] = arr(xt)
            data[f"step_{i:02d}_x0"] = arr(x0)
        data["latent"] = arr(result.samples)
    def persist(label, data):
        for k, v in data.items():
            if not np.isfinite(v).all(): raise RuntimeError(f"Nonfinite {label}/{k}")
        path = out / (label + ".npz")
        np.savez_compressed(path, **data)
        report["runs"][label] = dict(file=path.name, file_sha256=file_hash(path),
            tensors={k:fingerprint_value(torch.from_numpy(v)) for k,v in data.items()},
            coordinate_count=len(data["coords"]))
        save()
    def compare(base, other):
        metrics = {}
        for k in ("noise", *[f"step_{i:02d}_{s}" for i in range(1,13) for s in ("xt","x0")], "latent", "dense_logits", "pooled_logits"):
            a,b = base[k],other[k]
            delta = a.astype(np.float64)-b.astype(np.float64)
            metrics[k] = dict(exact=bool(np.array_equal(a,b)), max_abs=float(np.max(np.abs(delta))),
                relative_l2=float(np.linalg.norm(delta.ravel())/max(np.linalg.norm(a.astype(np.float64).ravel()),1e-30)),
                sign_mismatches=int(np.count_nonzero((a>0)!=(b>0))))
        a,b = set(map(tuple,base["coords"].tolist())),set(map(tuple,other["coords"].tolist()))
        def rows(s):
            return [dict(coord=list(c),baseline_logit=float(base["pooled_logits"][c[0],0,c[1],c[2],c[3]]),
                         variant_logit=float(other["pooled_logits"][c[0],0,c[1],c[2],c[3]])) for c in sorted(s)]
        return dict(tensors=metrics, ordered_coords_exact=bool(np.array_equal(base["coords"],other["coords"])),
                    added=rows(b-a),missing=rows(a-b),intersection=len(a&b),union=len(a|b))
    class CaptureComplete(Exception): pass
    baseline = {}
    conditions = {}
    capture = {}
    def get_cond(*args, **kwargs):
        result = original_cond(*args, **kwargs)
        resolution = args[1] if len(args)>1 else kwargs["resolution"]
        conditions[int(resolution)] = {k:host(v) for k,v in result.items()}
        return result
    def sample(model, noise, **kwargs):
        if model is not flow: raise RuntimeError("Unexpected sampler model")
        if capture: raise RuntimeError("Unexpected duplicate sparse sampler call")
        capture.update(noise=host(noise), cpu_rng=torch.get_rng_state().clone(),
                       cuda_rng=torch.cuda.get_rng_state().clone(),
                       kwargs={k:host(v) if torch.is_tensor(v) else v for k,v in kwargs.items()})
        baseline["noise"] = arr(noise)
        result = original_sample(model, noise, **kwargs)
        history(result, baseline)
        return result
    def decoder_hook(module, inputs, output):
        if not np.array_equal(arr(inputs[0]),baseline["latent"]):
            raise RuntimeError("Decoder input differs from captured terminal latent")
        baseline["dense_logits"] = arr(output)
        _, pooled = coords_from(output)
        baseline["pooled_logits"] = arr(pooled)
    def capture_sparse(*args, **kwargs):
        coords = original_sparse(*args, **kwargs)
        baseline["coords"] = arr(coords)
        capture["after_cpu_rng"] = torch.get_rng_state().clone()
        capture["after_cuda_rng"] = torch.cuda.get_rng_state().clone()
        raise CaptureComplete()
    try:
        if not p.low_vram or original_backend != "flash_attn":
            raise RuntimeError("Expected original low-VRAM FlashAttention worker")
        for name,expected in expected_weights.items():
            records = {k:fingerprint_value(v) for k,v in sorted(p.models[name].state_dict().items())}
            actual = hashlib.sha256(json.dumps(records,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            report["weights"][name] = dict(expected=expected,actual=actual,exact=actual==expected,records=records)
        save()
        if not all(v["exact"] for v in report["weights"].values()):
            raise RuntimeError("Historical sparse model fingerprints differ; no variants run")
        with torch.no_grad(), ExitStack() as stack:
            stack.enter_context(patch.object(p,"get_cond",get_cond))
            stack.enter_context(patch.object(p,"sample_sparse_structure",capture_sparse))
            stack.enter_context(patch.object(sampler,"sample",sample))
            hook = decoder.register_forward_hook(decoder_hook)
            stack.callback(hook.remove)
            try:
                p.run(image,seed=params.seed,preprocess_image=params.preprocess_image,pipeline_type=params.pipeline_type)
            except CaptureComplete:
                pass
            else:
                raise RuntimeError("Sparse capture failed to stop at boundary")
        if set(conditions) != {512,1024}: raise RuntimeError("Both original conditioning tensors required")
        if any(not torch.equal(capture["kwargs"][k],v) for k,v in conditions[512].items()):
            raise RuntimeError("Sampler conditioning differs from captured 512 conditioning")
        if not np.array_equal(baseline["coords"], arr(coords_from(torch.from_numpy(baseline["dense_logits"]))[0])):
            raise RuntimeError("Original occupancy extraction differs from captured logits")
        np.savez_compressed(out/"conditioning-and-rng.npz", **{f"cond_{r}_{k}":arr(v) for r,c in conditions.items() for k,v in c.items()},
                            **{k:arr(capture[k]) for k in ("cpu_rng","cuda_rng","after_cpu_rng","after_cuda_rng")})
        report["conditioning_file_sha256"] = file_hash(out/"conditioning-and-rng.npz")
        report["conditioning"] = {str(r):{k:fingerprint_value(v) for k,v in c.items()} for r,c in conditions.items()}
        report["sampler_params"] = {k:v for k,v in capture["kwargs"].items() if not torch.is_tensor(v)}
        report["historical_match"] = dict(coords=fingerprint_value(torch.from_numpy(baseline["coords"]))["sha256"]==expected_coords,
            conditioning=all(report["conditioning"]["512"][k]["sha256"]==v for k,v in expected_cond.items()))
        persist("baseline",baseline)
        if not all(report["historical_match"].values()):
            report["status"]="baseline_mismatch"; save(); return dict(sparse_status=report["status"],variants=0)
        # Restore the identical actual input tensors and RNG for each replay.
        def replay(label, math_attention=False):
            data={"noise":arr(capture["noise"])}
            torch.set_rng_state(capture["cpu_rng"])
            torch.cuda.set_rng_state(capture["cuda_rng"])
            attention.BACKEND="sdpa" if math_attention else original_backend
            flow.to(p.device)
            try:
                kwargs={k:v.to(p.device) if torch.is_tensor(v) else v for k,v in capture["kwargs"].items()}
                with torch.no_grad(), ExitStack() as stack:
                    if math_attention: stack.enter_context(sdpa_kernel(SDPBackend.MATH))
                    result=original_sample(flow,capture["noise"].to(p.device).clone(),**kwargs)
                    history(result,data)
                    latent=result.samples
            finally:
                flow.cpu()
            decoder.to(p.device)
            try:
                with torch.no_grad():
                    logits=decoder(latent); coords,pooled=coords_from(logits)
                    data.update(dense_logits=arr(logits),pooled_logits=arr(pooled),coords=arr(coords))
            finally:
                decoder.cpu()
            torch.cuda.synchronize()
            persist(label,data)
            report["comparisons"][label]=compare(baseline,data);save()
            return data
        repeat=replay("native-repeat")
        if not all(v["exact"] for v in report["comparisons"]["native-repeat"]["tensors"].values()) or not report["comparisons"]["native-repeat"]["ordered_coords_exact"]:
            report["status"]="native_repeat_mismatch";save();return dict(sparse_status=report["status"],variants=0)
        del repeat
        replay("sdpa-math",math_attention=True)
        report["status"]="completed";save()
        return dict(sparse_status=report["status"],variants=1)
    except Exception as exc:
        report["status"]="failed";report["error"]=str(exc);save();raise
    finally:
        attention.BACKEND=original_backend
        if "after_cpu_rng" in capture:
            torch.set_rng_state(capture["after_cpu_rng"])
            torch.cuda.set_rng_state(capture["after_cuda_rng"])
        flow.cpu();decoder.cpu()


def run(worker,event,body):
    if os.getenv("SPATIALA_DECODER_DIAGNOSTICS")!="1":
        raise ValueError("Explicit diagnostic mode is disabled")
    for flag in ("SPATIALA_MEM_PROFILE","SPATIALA_GEOMETRY_TRACE","SPATIALA_GEOMETRY_DEPTH","SPATIALA_DUAL_GRID_ROI","SPATIALA_MEMORY_ONLY"):
        if os.getenv(flag)!="1": raise ValueError("Diagnostic requires "+flag+"=1")
    if os.getenv("SPATIALA_RELEASE_UPSAMPLE_CACHE","0")!="0":
        raise ValueError("Preserve established upsample cache policy")
    job,source,params,fp=validate_request(body)
    with worker.lock:
        store=worker.store or ArtifactStore(quota_bytes=int(os.environ["SPATIALA_VOLUME_QUOTA_BYTES"]))
        destination=store.job(job)/"diagnostic-manifest.json"
        if destination.exists():
            result=json.loads(destination.read_text())
            if result["request_fingerprint"]!=fp: raise ValueError("Diagnostic identity mismatch")
            return result
        store.headroom(minimum=2*1024**3)
        source_job=store.job(source)
        checkpoint=None; image=None; reference=None
        if body["diagnostic"] in ("capture-shape","capture-sparse"):
            manifest=json.loads((source_job/"manifest.json").read_text())
            source_path=source_job/"input.png"
            if not source_path.resolve().is_relative_to(store.root) or source_path.stat().st_size>32*1024**2:
                raise ValueError("Invalid source image")
            if sha256_file(source_path)!=body["input_sha256"] or manifest["request_fingerprint"]!=fingerprint(body["input_sha256"],params.model_dump()):
                raise ValueError("Source input/parameters do not match previous generation")
            image=_decode_uploaded_image(source_path.read_bytes())
            reference=previous_reference(store,source_job,manifest)
        else:
            src=json.loads((source_job/"diagnostic-manifest.json").read_text())
            if src["input_sha256"]!=body["input_sha256"] or src["params"]!=params.model_dump():
                raise ValueError("Checkpoint request mismatch")
            checkpoint=(store.root/src["profile_prefix"]/"decoder-evidence").resolve()
            if not checkpoint.is_relative_to(source_job.resolve()):
                raise ValueError("Checkpoint path escapes source job")
            verify_index(checkpoint)
        with store.claim(job,fp,event.get("id")) as (attempt,directory):
            import torch
            policy=validate_cuda(torch,params.pipeline_type)
            if "RTX 6000 Ada" not in policy["name"]:
                raise ValueError("Diagnostic requires the same RTX 6000 Ada architecture")
            started=time.monotonic()
            monitor=DeviceMemory(directory/"device-memory.json",torch.cuda,budget_bytes=policy["budget_bytes"])
            try:
                with monitor:
                    monitor.mark("loading_weights")
                    if worker.engine is None: worker.engine=Trellis2Engine()
                    engine=worker.engine
                    if engine.status!="ready": engine._load_worker()
                    if engine.status!="ready": raise RuntimeError("Model initialization failed")
                    monitor.mark("shape_diagnostic")
                    if body["diagnostic"]=="capture-sparse":
                        result=sparse_experiment(engine,directory,image,params)
                        prefix=(directory/"sparse-experiment").relative_to(store.root).as_posix()+"/"
                    else:
                        with profile_job(engine,directory,params,_is_oom_like,honor_env=False) as probe:
                            result=shape_diagnosis(engine,probe,image,params,checkpoint,reference)
                            prefix=probe.directory.relative_to(store.root).as_posix()+"/"
                    if not engine._release_vram(offload_models=True):
                        raise RuntimeError("Worker cleanup failed")
                output=dict(schema_version=SCHEMA_VERSION,status="diagnostic_completed",job_id=job,
                            attempt_id=attempt,request_fingerprint=fp,source_job_id=source,input_sha256=body["input_sha256"],
                            params=params.model_dump(),revision=os.getenv("SPATIALA_REVISION","unknown"),
                            profile_prefix=prefix,seconds=time.monotonic()-started,
                            device_memory=monitor.report,**result)
                publish_json(destination,output)
                return output
            except Exception as error:
                # The claim persists; there is no silent retry or partial success.
                if worker.engine is not None:
                    try: worker.engine._release_vram(offload_models=True)
                    except Exception: LOG.exception("Diagnostic cleanup failed")
                    worker.engine=None
                publish_json(store.job(job)/"status.json",dict(status="FAILED",job_id=job,error=str(error)[:2000]))
                raise
