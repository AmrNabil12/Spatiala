"""Test 3: matched, stage-only high-shape conditioning intervention.

The source is a completed Test 2 profile. Never call pipeline.run, texture
sampling/decoding, mesh repair, remeshing, UV processing or GLB export.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

import numpy as np
from PIL import Image

if __package__:
    from .cavity_depth import BUDGET, Config, CavityTrace, DepthRaster, encode, measure
    from .cavity_upstream import windows
    from .dual_grid_roi import compare_depth
    from .artifact_store import ArtifactStore, publish_json
    from .device_memory import DeviceMemory
    from .gpu_policy import validate_cuda
    from .server import GenerationParams, Trellis2Engine
    from .geometry_fingerprint import runtime_provenance
    from pipeline.job_protocol import SCHEMA_VERSION, fingerprint, identifier, sha256_file, validate_manifest
else:
    from cavity_depth import BUDGET, Config, CavityTrace, DepthRaster, encode, measure
    from cavity_upstream import windows
    from dual_grid_roi import compare_depth
    from artifact_store import ArtifactStore, publish_json
    from device_memory import DeviceMemory
    from gpu_policy import validate_cuda
    from server import GenerationParams, Trellis2Engine
    from geometry_fingerprint import runtime_provenance
    from job_protocol import SCHEMA_VERSION, fingerprint, identifier, sha256_file, validate_manifest

MODE = "cavity-upstream-test3"
SOURCE_REVISION = "315278e8c9ba65e653414970e575888c1bea21a4"
ALT_RESOLUTION = 1536
STAGES = ("environment", "conditioning_baseline", "high_shape_baseline",
          "raw_baseline", "conditioning_alternative", "high_shape_alternative",
          "raw_alternative")
FLAGS = dict(SPATIALA_WORKER_MODE="queue", SPATIALA_GPU_TIER="48",
             SPATIALA_QUALIFIED_PIPELINES="1536_cascade", SPATIALA_MEMORY_ONLY="1",
             SPATIALA_RELEASE_UPSAMPLE_CACHE="0", SPATIALA_1536_SPARSE_SDPA="1",
             SPATIALA_VANILLA_EXPORT="0", SPATIALA_CAVITY_TEST3="1",
             SPATIALA_CAVITY_TEST2="0", SPATIALA_MEM_PROFILE="0",
             SPATIALA_GEOMETRY_TRACE="0", SPATIALA_GEOMETRY_DEPTH="0",
             SPATIALA_DUAL_GRID_ROI="0")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def identity(input_sha, params, source, index_sha):
    return fingerprint(input_sha, dict(params=params, diagnostic=MODE,
        source_job_id=source, source_index_sha256=index_sha,
        alternative_conditioning_resolution=ALT_RESOLUTION))


def array_sha(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def exact(a, b):
    a, b = np.asarray(a), np.asarray(b)
    same_shape = a.shape == b.shape and a.dtype == b.dtype
    return dict(shape=list(a.shape), dtype=str(a.dtype), sha256=array_sha(a),
                reference_sha256=array_sha(b), exact=bool(same_shape and np.array_equal(a,b)),
                max_abs=float(np.max(np.abs(a.astype(np.float64)-b))) if same_shape and a.size else None)


class Reference:
    """Verify source index and all consumed artifacts before interpreting them."""
    def __init__(self, folder, manifest, expected_index):
        self.folder = Path(folder).resolve()
        self.manifest = manifest
        require(manifest["revision"] == SOURCE_REVISION and manifest["decoded_resolution"] == 1536
                and manifest["requested_pipeline"] == "1536_cascade", "Expected completed Test 2 cascade")
        validate_manifest(manifest, manifest["job_id"], manifest["request_fingerprint"])
        index_path = self.folder/"index.json"
        require(index_path.stat().st_size <= 1024**2 and
                sha256_file(index_path) == manifest["cavity_index_sha256"] == expected_index,
                "Source index mismatch")
        self.index = read(index_path)
        require(len(self.index) <= 512 and sum(v["bytes"] for v in self.index.values()) <= BUDGET,
                "Oversized source evidence")
        self.report = read(self.checked("report.json"))
        self.summary = read(self.checked("upstream-summary.json"))
        self.config = Config.model_validate_json(self.checked("config.json").read_bytes())
        self.params = GenerationParams.model_validate(self.report["params"]).model_dump()
        self.input_sha = self.report["input_sha256"]
        require(self.summary["complete"] and not self.summary["missing"] and not self.summary["errors"]
                and self.report["job_id"] == manifest["job_id"]
                and self.report["attempt_id"] == manifest["attempt_id"]
                and self.report["revision"] == manifest["revision"]
                and self.report["config_sha256"] == self.config.digest() == manifest["cavity_config_sha256"]
                and fingerprint(self.input_sha, self.params) == self.report["request_fingerprint"]
                == manifest["request_fingerprint"], "Source identity or upstream capture incomplete")
        self.raw_paths = {}
        for v in self.config.views:
            names = [name for name in self.index if re.fullmatch(r"\d+-raw_dual_grid-"+v.name+r"\.npz",name)]
            require(len(names)==1, "Missing source raw depth "+v.name)
            self.raw_paths[v.name] = self.checked(names[0])
        self.processed_path = self.checked("processed.png")

    def checked(self, name):
        require(isinstance(name,str) and re.fullmatch(r"[a-zA-Z0-9_-]+\.(?:npz|png|json|jsonl|txt)",name)
                and name in self.index, "Unindexed or unsafe evidence name")
        item = self.index[name]
        path = (self.folder/name).resolve()
        require(path.is_relative_to(self.folder) and 0 <= item["bytes"] <= BUDGET
                and path.stat().st_size == item["bytes"] and sha256_file(path) == item["sha256"],
                "Source evidence mismatch: "+name)
        return path

    def stage(self, name):
        rows = [r for r in self.report["stages"] if r["stage"]==name]
        require(len(rows)==1 and "skipped" not in rows[0], "Source stage absent: "+name)
        return rows[0]

    def array(self, name):
        entry = self.summary["entries"][name]
        with np.load(self.checked(entry["file"]),allow_pickle=False) as z:
            require(set(z.files)==set(entry["arrays"]), "Source array keys mismatch")
            data = {k:z[k] for k in z.files}
        for k,a in data.items():
            meta = entry["arrays"][k]
            require(list(a.shape)==meta["shape"] and str(a.dtype)==meta["dtype"],
                    "Source array metadata mismatch: "+name)
        return data

    def raw(self, name):
        with np.load(self.raw_paths[name],allow_pickle=False) as z:
            return z["depth"],z["second"]

    def processed(self):
        with Image.open(self.processed_path) as image:
            result = image.copy()
        row = self.stage("preprocess")
        require(result.mode=="RGB" and list(result.size)==row["size"]
                and hashlib.sha256(result.tobytes()).hexdigest()==row["pixel_sha256"],
                "Processed image pixels differ from Test 2")
        return result

    def preflight_arrays(self):
        high=self.array("shape_high")
        low=self.array("shape_low")
        cond=self.array("conditioning_1024")
        for data, name, grid in ((high,"shape_high",96),(low,"shape_low",32)):
            c,f=data["coords"],data["feats"]
            require(c.dtype==np.int32 and f.dtype==np.float32 and c.shape==(len(f),4)
                    and f.ndim==2 and len(c)>0 and len(c)<49152
                    and np.all(c[:,0]==0) and np.all(c[:,1:]>=0) and np.all(c[:,1:]<grid)
                    and np.isfinite(f).all() and len(np.unique(c,axis=0))==len(c),
                    "Invalid full shape checkpoint")
            row=self.stage(name)
            require(array_sha(c)==row["coords"]["sha256"] and array_sha(f)==row["latent"]["sha256"],
                    "Shape checkpoint fingerprint mismatch")
        require(set(cond)=={"cond","neg_cond"} and cond["cond"].shape==(1,4101,1024)
                and cond["cond"].dtype==np.float32 and cond["neg_cond"].dtype==np.float32
                and cond["neg_cond"].shape==cond["cond"].shape and not cond["neg_cond"].any()
                and np.isfinite(cond["cond"]).all()
                and array_sha(cond["cond"])==self.stage("condition_1024")["conditioning"]["sha256"],
                "Invalid source conditioning")
        # Validate high coordinates against the exact saved cascade quantization,
        # not a guessed coordinate order.
        up=self.array("cascade_upsample")["coords"]
        quant=up.copy()
        quant[:,1:]=((up[:,1:].astype(np.float32)+.5)/512*96).astype(np.int32)
        require(np.array_equal(np.unique(quant,axis=0),high["coords"]),
                "High coordinates do not match captured cascade quantization")
        return low,high,cond


def depth_comparison(a,b):
    require(a.shape==b.shape and a.ndim==2 and not np.isnan(a).any() and not np.isnan(b).any(),
            "Invalid depth arrays")
    return compare_depth(a,b,np.ones(a.shape,bool),tol=2e-6)


def parity(first,second,ref,view):
    a,b=ref.raw(view.name)
    one,two=depth_comparison(a,first),depth_comparison(b,second)
    return dict(first=one,second=two,exact=bool(np.array_equal(a,first) and np.array_equal(b,second)),
        passed=all(x["hit_mismatch"]==0 and x["pixels_over_tolerance"]==0 for x in (one,two)))


def region_metrics(first,second,view,thresholds):
    masks=view.masks()
    return {r.name:measure(first,second,masks[r.name],r,thresholds,2*view.parallel_scale/view.full_size)
            for r in view.regions}


def compare_regions(base,alt,thresholds):
    out={}
    for name,a in base.items():
        b=alt[name]
        pa,pb=a["relative_p05_p50_p95"],b["relative_p05_p50_p95"]
        median_delta=pb[1]-pa[1] if pa and pb else None
        delta_no_hit=b["no_hit"]-a["no_hit"]
        control=a["role"] in ("rim","housing","control","pinhole")
        out[name]=dict(role=a["role"],median_delta=median_delta,no_hit_delta=delta_no_hit,
            control_drift=bool(control and (median_delta is None or abs(median_delta)>.002 or abs(delta_no_hit)>.05)),
            sensitivity=[dict(threshold=t,
                recessed_before=sa["recessed"],recessed_after=sb["recessed"],
                recessed_delta=sb["recessed"]-sa["recessed"],
                shallow_delta=sb["shallow"]-sa["shallow"]) for t,sa,sb in
                zip(thresholds,a["sensitivity"],b["sensitivity"],strict=True)])
    return out


def suppression_mask(vertices,faces,view,band):
    """Diagnostic excision only, with all three corners inside one eroded ROI.

    Not a mesh repair. A resulting no-hit can be an artificial hole.
    """
    require(np.isfinite(band) and band>0, "Invalid suppression band")
    matrix=view.matrix("upstream")
    q=vertices @ matrix[:,:3].T + matrix[:,3]
    w,h=view.size
    valid=(q[:,0]>=0)&(q[:,0]<w)&(q[:,1]>=0)&(q[:,1]<h)&(q[:,2]>=view.near)&(q[:,2]<=view.far)
    ids=np.flatnonzero(valid)
    x,y=q[ids,0].astype(int),q[ids,1].astype(int)
    remove=np.zeros(len(faces),bool)
    masks=view.masks()
    # Restrict to one chosen view's expected interior; never delete from
    # rim/housing/control regions even if polygons overlap.
    protected=np.zeros((h,w),bool)
    for r in view.regions:
        if r.role not in ("interior","through"):
            protected |= masks[r.name]
    for r in view.regions:
        if r.role not in ("interior","through"):
            continue
        rel=q[ids,2]-(r.plane[0]+r.plane[1]*q[ids,0]+r.plane[2]*q[ids,1])
        selected=ids[masks[r.name][y,x]&~protected[y,x]&(np.abs(rel)<=band)]
        mask=np.zeros(len(vertices),bool)
        mask[selected]=True
        remove |= mask[faces].all(axis=1)
    return remove


def cpu_experiment(ref, output, raster, view_name):
    """Uses the captured actual converter output; costs no GPU time."""
    target=next((v for v in ref.config.views if v.name==view_name),None)
    require(target is not None, "Unknown target view")
    require(any(r.role in ("interior","through") for r in target.regions),"No target interiors")
    data=ref.array("converter")
    v,f=data["gpu_vertices"],data["gpu_faces"]
    require(v.dtype==np.float32 and f.dtype==np.int32 and np.isfinite(v).all()
            and len(f)>0 and np.all(f>=0) and np.all(f<len(v)), "Invalid captured native geometry")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    views=windows(ref.config)
    baseline={}
    result=dict(source_job_id=ref.manifest["job_id"],
        source_index_sha256=ref.manifest["cavity_index_sha256"],
        config_sha256=ref.config.digest(),target_view=view_name,baseline={},experiments=[],
        limitations=["Removing triangles intentionally creates boundary edges. It is not a candidate production repair.",
                     "Deeper finite hits do not prove a physically valid cavity or usable connector walls.",
                     "No-hit may be an artificial hole or a surface beyond the clip interval."])
    for view,(a,b,_,_,_) in zip(ref.config.views,raster.layers(v,f,views,max_local=0),strict=True):
        result["baseline"][view.name]=parity(a,b,ref,view)
        baseline[view.name]=region_metrics(a,b,view,ref.config.thresholds)
    result["baseline_passed"]=all(x["passed"] for x in result["baseline"].values())
    if not result["baseline_passed"]:
        publish_json(output/"cpu-report.json",result)
        return result
    for i,band in enumerate(ref.config.thresholds):
        remove=suppression_mask(v,f,target,band)
        item=dict(band=band,removed_faces=int(remove.sum()),views={})
        for view,(a,b,_,_,_) in zip(ref.config.views,raster.layers(v,f[~remove],views,max_local=0),strict=True):
            metrics=region_metrics(a,b,view,ref.config.thresholds)
            item["views"][view.name]=dict(metrics=metrics,changes=compare_regions(
                baseline[view.name],metrics,ref.config.thresholds))
            np.savez_compressed(output/("cpu-band%d-%s.npz"%(i,view.name)),depth=a,second=b)
        result["experiments"].append(item)
    publish_json(output/"cpu-report.json",result)
    return result


def high_rng_state(seed, sparse_shape, low_shape):
    """Reconstruct only the preceding CPU noise draws, no model execution."""
    import torch
    g=torch.Generator(device="cpu").manual_seed(seed)
    torch.randn(tuple(sparse_shape),generator=g,device="cpu",dtype=torch.float32)
    torch.randn(tuple(low_shape),generator=g,device="cpu",dtype=torch.float32)
    return g.get_state()


def gpu_experiment(engine, ref, arrays, trace, monitor):
    import torch
    import memory_only
    from trellis2.modules.attention import config as dense
    from trellis2.modules.sparse import config as sparse
    p=engine._pipeline
    low,high,original_cond=arrays
    require(engine.low_vram and dense.BACKEND=="flash_attn" and sparse.ATTN=="flash_attn"
            and torch.get_default_dtype()==torch.float32, "Unexpected production execution context")
    old_env=ref.stage("environment")
    current=runtime_provenance()
    hub=Path(os.environ.get("HF_HOME","/runpod-volume/hf_cache"))/"hub"
    cached={k:(hub/k/"refs/main").read_text().strip() for k in old_env.get("cached_revisions",{})
            if (hub/k/"refs/main").is_file()}
    env_match=all(current.get(k)==old_env.get(k) for k in ("packages","sources"))
    cached_match=cached==old_env.get("cached_revisions",{})
    trace.rows.append(dict(stage="environment",gpu=engine.gpu_name,low_vram=engine.low_vram,
        runtime=current,cached_revisions=cached,package_source_match=env_match,
        cached_revision_match=cached_match,dense=dense.BACKEND,sparse=sparse.ATTN))
    if not env_match or not cached_match:
        return "blocked_runtime_provenance"
    model=p.models["shape_slat_flow_model_1024"]
    model_lr=p.models["shape_slat_flow_model_512"]
    ss=p.models["sparse_structure_flow_model"]
    require(low["feats"].shape[1]==model_lr.in_channels and high["feats"].shape[1]==model.in_channels,
            "Unexpected latent channels")
    seed=ref.params["seed"]
    state=high_rng_state(seed,(1,ss.in_channels,ss.resolution,ss.resolution,ss.resolution),
                         (len(low["coords"]),model_lr.in_channels))
    g=torch.Generator(device="cpu")
    g.set_state(state)
    noise_expected=torch.randn((len(high["coords"]),model.in_channels),generator=g,
                                device="cpu",dtype=torch.float32).numpy()
    trace.arrays("high-noise.npz",noise=noise_expected,coords=high["coords"])
    image=ref.processed()

    def condition(size,label):
        monitor.mark(label)
        start=time.monotonic()
        # This is the exact already-preprocessed source image; no new crop,
        # sharpening, background removal, or synthetic image detail.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            result=p.get_cond([image],size)
        host={k:v.detach().cpu().contiguous().numpy() for k,v in result.items()}
        del result
        torch.cuda.empty_cache()
        row=dict(stage=label,resolution=size,seconds=time.monotonic()-start,
                 arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=array_sha(v)) for k,v in host.items()})
        require(set(host)=={"cond","neg_cond"} and host["cond"].dtype==np.float32
                and host["cond"].shape==(1,(size//16)**2+5,1024)
                and host["neg_cond"].dtype==np.float32
                and host["neg_cond"].shape==host["cond"].shape and not host["neg_cond"].any()
                and np.isfinite(host["cond"]).all(),"Unexpected DINO conditioning shape")
        trace.rows.append(row)
        return host,row

    def sample(conditioning,label):
        monitor.mark(label)
        start=time.monotonic()
        seen=[]
        original=p.shape_slat_sampler.sample
        def observed(flow,noise,*args,**kwargs):
            require(flow is model and not seen,"Unexpected shape sampler invocation")
            match=exact(noise.feats.detach().cpu().numpy(),noise_expected)
            coord_match=exact(noise.coords.detach().cpu().numpy(),high["coords"])
            seen.append(dict(noise=match,coords=coord_match))
            require(match["exact"] and coord_match["exact"],"Actual high noise or coordinates differ")
            return original(flow,noise,*args,**kwargs)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]), patch.object(
                p.shape_slat_sampler,"sample",observed):
            torch.manual_seed(seed)
            torch.set_rng_state(state)
            c=torch.from_numpy(high["coords"]).to(p.device)
            cond={k:torch.from_numpy(v).to(p.device) for k,v in conditioning.items()}
            latent=p.sample_shape_slat(cond,model,c)
        require(len(seen)==1,"High sampler not observed")
        data=dict(coords=latent.coords.detach().cpu().numpy(),feats=latent.feats.detach().cpu().numpy())
        row=dict(stage=label,seconds=time.monotonic()-start,noise=seen[0],
                 coords=exact(data["coords"],high["coords"]),latent=exact(data["feats"],high["feats"]))
        require(row["coords"]["exact"] and np.isfinite(data["feats"]).all(),"Fixed high coordinates changed")
        trace.rows.append(row)
        del c,cond
        torch.cuda.empty_cache()
        return latent,data,row

    def decode(latent,label,reference):
        monitor.mark(label)
        start=time.monotonic()
        # Preserve the final decoder's memory-only scope; there is no texture
        # sampler and no decode_latent() call in this experiment.
        with memory_only.final_shape_decode():
            meshes,subs=p.decode_shape_slat(latent,1536)
        require(len(meshes)==1,"Expected one raw shape mesh")
        mesh=meshes[0]
        row=dict(stage=label,vertices=len(mesh.vertices),faces=len(mesh.faces),views={})
        maps={}
        for view,(a,b,_,_,_) in zip(ref.config.views,trace.raster.layers(
                mesh.vertices,mesh.faces,windows(ref.config),max_local=0),strict=True):
            metrics=region_metrics(a,b,view,ref.config.thresholds)
            trace.arrays(label+"-"+view.name+".npz",depth=a,second=b)
            row["views"][view.name]=dict(metrics=metrics)
            if reference is None:
                row["views"][view.name]["source_parity"]=parity(a,b,ref,view)
            else:
                row["views"][view.name]["changes"]=compare_regions(reference[view.name],metrics,
                                                                    ref.config.thresholds)
            maps[view.name]=metrics
        row["seconds"]=time.monotonic()-start
        trace.rows.append(row)
        del mesh,meshes,subs
        torch.cuda.empty_cache()
        return row,maps

    with torch.no_grad():
        recomputed,row=condition(1024,"conditioning_baseline")
        row["source_parity"]={k:exact(v,original_cond[k]) for k,v in recomputed.items()}
        if not all(v["exact"] for v in row["source_parity"].values()):
            return "blocked_conditioning_baseline"
        del recomputed
        latent,base,row=sample(original_cond,"high_shape_baseline")
        trace.arrays("baseline-high.npz",**base)
        if not row["latent"]["exact"]:
            del latent,base
            return "blocked_high_latent_baseline"
        raw,metrics=decode(latent,"raw_baseline",None)
        del latent,base
        torch.cuda.empty_cache()
        old=ref.stage("raw_dual_grid")
        raw["source_counts_match"]=(raw["vertices"],raw["faces"])==(old["vertices"],old["faces"])
        if not raw["source_counts_match"] or not all(v["source_parity"]["passed"] for v in raw["views"].values()):
            return "blocked_raw_baseline"
        alt,row=condition(ALT_RESOLUTION,"conditioning_alternative")
        trace.arrays("alternative-conditioning.npz",**alt)
        latent,data,row=sample(alt,"high_shape_alternative")
        trace.arrays("alternative-high.npz",**data)
        del alt,data
        decode(latent,"raw_alternative",metrics)
        del latent
    return "paired_intervention_completed"


def run(worker,event,body):
    """Only explicit Test 3 requests reach this route. No GLB completion."""
    require(set(body)=={"schema_version","diagnostic","client_job_id","source_job_id","source_index_sha256"}
            and body["diagnostic"]==MODE and type(body["schema_version"]) is int
            and body["schema_version"]==SCHEMA_VERSION,"Invalid Test 3 request")
    require(all(os.getenv(k)==v for k,v in FLAGS.items()),"Test 3 endpoint flags do not match")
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
            require(result["request_fingerprint"]==fp,"Existing Test 3 request differs")
            return result
        arrays=ref.preflight_arrays()
        ref.processed()
        store.headroom(minimum=2*1024**3+BUDGET)
        with store.claim(job,fp,event.get("id")) as (attempt,directory):
            import torch
            policy=validate_cuda(torch,"1536_cascade")
            require("6000 ada" in policy["name"].lower(),"Test 3 requires the same Ada architecture")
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
                    trace=CavityTrace(directory/"cavity-test3",ref.config,dict(
                        job_id=job,attempt_id=attempt,source_job_id=source,source_index_sha256=index_sha,
                        request_fingerprint=fp,revision=os.getenv("SPATIALA_REVISION","unknown"),
                        source_revision=manifest["revision"],source_params=ref.params,
                        alternative_conditioning_resolution=ALT_RESOLUTION,
                        executed_stages="conditioning; high-shape flow; raw shape decode only",
                        excluded_stages=["sparse diffusion","low shape diffusion","cascade upsampling",
                            "texture diffusion","texture decode","hole filling","remeshing","simplification","UV","GLB"]))
                    outcome=gpu_experiment(engine,ref,arrays,trace,monitor)
                    trace.identity["outcome"]=outcome
                    trace.identity["limitations"]=[
                        "1536 conditioning changes tokenization granularity, not source image information.",
                        "A larger conditioning sequence is outside the established 1024 training/inference route.",
                        "Fixed high coordinate support may itself limit cavity recovery.",
                        "Local depth improvement does not demonstrate global quality or a valid final GLB."]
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
