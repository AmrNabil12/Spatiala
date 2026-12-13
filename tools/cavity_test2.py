"""Run one matched Test 2 on the existing isolated Test 1 endpoint.

No endpoint creation or mutation; set the immutable image and opt-in flag in
RunPod first. Resume only reads the recorded job, never submits a duplicate.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile

import httpx
import numpy as np

from tools import cavity_test1 as t1
from pipeline.job_protocol import fingerprint, sha256_file, validate_manifest
from pipeline.runpod_queue_client import save_receipt
from runpod.cavity_depth import Config, BUDGET, DepthRaster, measure
from runpod.cavity_upstream import (windows,replay_converter,intersecting_faces,canonical,
                                    compare_depth,subdivision_check,sparse_check,select)

TEST1_REV="a534cc76068813285d2f5da0d19133f67ccdde5b"
TEST1_JOB="f55f80a4f92a4b0c99e54c2ec55157e4"
TEST1_ATTEMPT="82948c35c6f047a5bcfc4af3f2213ab4"
TEST1_CONFIG="875e94098a5b29d958cee050a80503a5f8c9dca0c41a92e41a1b35d794097dbf"
TEST1_INDEX="2299874b5d9d8775b2500635546de77c3234d3be9019d432f1a9d3c2b8777187"
OLD=t1.OUT
OUT=t1.ROOT/"output/cavity-test2"
check=t1.check
read=t1.read


def verify_index(folder,expected):
    check(sha256_file(folder/"index.json")==expected,"Evidence index SHA mismatch")
    index=read(folder/"index.json")
    check(len(index)<=512 and sum(x["bytes"] for x in index.values())<=BUDGET,"Evidence cap exceeded")
    for name,item in index.items():
        check(Path(name).name==name and "/" not in name and "\\" not in name,"Unsafe indexed name")
        path=folder/name
        check(path.stat().st_size==item["bytes"] and sha256_file(path)==item["sha256"],
              "Evidence mismatch: "+name)
    return index


def baseline(folder):
    m=read(folder/"manifest.json")
    check(m["job_id"]==TEST1_JOB and m["attempt_id"]==TEST1_ATTEMPT and m["revision"]==TEST1_REV
          and m["cavity_index_sha256"]==TEST1_INDEX and m["decoded_resolution"]==1536,"Wrong Test 1 baseline")
    verify_index(folder,TEST1_INDEX)
    r=read(folder/"report.json")
    config=Config.model_validate_json((folder/"config.json").read_bytes())
    params=r["params"]
    check(config.digest()==TEST1_CONFIG==m["cavity_config_sha256"]==r["config_sha256"]
          and r["input_sha256"]==t1.INPUT and sha256_file(t1.SOURCE/"input.png")==t1.INPUT
          and fingerprint(t1.INPUT,params)==r["request_fingerprint"]==m["request_fingerprint"],
          "Test 1 input/config/request mismatch")
    validate_manifest(m,TEST1_JOB,m["request_fingerprint"])
    return config,params,r


def preflight():
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=t1.ROOT,text=True).strip()
    sha=git("rev-parse","HEAD")
    check(git("branch","--show-current")=="diagnose/cavity-preservation" and
          git("rev-parse","origin/diagnose/cavity-preservation")==sha and sha!=TEST1_REV and
          not git("status","--porcelain","--untracked-files=no"),"Pull the clean Test 2 diagnostic revision first")
    old=read(OLD/"deployment.json")
    endpoint=old["endpoint_id"]
    check(endpoint!=t1.PRODUCTION,"Refusing production endpoint")
    with httpx.Client(headers={"Authorization":"Bearer "+os.environ["RUNPOD_API_KEY"]},timeout=30) as api:
        actual=api.get(t1.API+"/"+endpoint).raise_for_status().json()
    env=actual["env"]
    required=dict(commit_id=sha,SPATIALA_CAVITY_TRACE="1",SPATIALA_CAVITY_TEST2="1",
                  SPATIALA_MEMORY_ONLY="1",SPATIALA_1536_SPARSE_SDPA="1",
                  SPATIALA_RELEASE_UPSAMPLE_CACHE="0",SPATIALA_VANILLA_EXPORT="0",
                  SPATIALA_MEM_PROFILE="0",SPATIALA_GEOMETRY_TRACE="0",
                  SPATIALA_GEOMETRY_DEPTH="0",SPATIALA_DUAL_GRID_ROI="0",
                  SPATIALA_GPU_TIER="48",SPATIALA_QUALIFIED_PIPELINES="1536_cascade")
    check(actual["id"]==endpoint and actual["image"]==t1.IMAGE+sha and
          all(env.get(k)==v for k,v in required.items()) and
          actual["workers"]["min"]==0 and actual["workers"]["max"]==1 and
          (t1.VOLUME in actual.get("networkVolumes",[]) or
           any(m["volumeId"]==t1.VOLUME for m in actual.get("mounts",{}).get("network",[]))),
          "Diagnostic endpoint image/env/scaling/volume mismatch")
    check(not (OUT/"job-receipt.json").exists(),"Receipt already exists: use resume")
    save_receipt(OUT/"deployment.json",dict(revision=sha,endpoint_id=endpoint,image=t1.IMAGE+sha))


def load_npz(path):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def stage(report,name):
    return next(x for x in report["stages"] if x["stage"]==name)


def raw_file(folder,view):
    paths=list(folder.glob("*-raw_dual_grid-"+view+".npz"))
    check(len(paths)==1,"Missing or ambiguous raw depth "+view)
    return paths[0]


def report_depth(a,b,mask):
    return compare_depth(a,b,mask,tol=2e-6)


def region_support(data,config):
    c=data["coords"]; grid=int(data["grid"])
    world=data["gpu_vertices"]
    result={}
    for view in config.views:
        m=view.matrix("upstream")
        q=world @ m[:,:3].T + m[:,3]
        w,h=view.size
        valid=(q[:,0]>=0)&(q[:,0]<w)&(q[:,1]>=0)&(q[:,1]<h)&(q[:,2]>=view.near)&(q[:,2]<=view.far)
        ids=np.flatnonzero(valid)
        x,y=q[ids,0].astype(int),q[ids,1].astype(int)
        masks=view.masks()
        for region in view.regions:
            i=ids[masks[region.name][y,x]]
            rel=q[i,2]-(region.plane[0]+region.plane[1]*q[i,0]+region.plane[2]*q[i,1])
            flags=data["intersected_flag"][i]
            result[view.name+"."+region.name]=dict(rows=len(i),role=region.role,
                positive_flags=int(flags.sum()),relative_depth_p05_p50_p95=np.percentile(rel,[5,50,95]).tolist() if len(i) else [],
                thresholds=[dict(threshold=t,shallow_rows=int((rel<=t).sum()),
                                 recessed_rows=int((rel>t).sum()),
                                 shallow_positive_flags=int(flags[rel<=t].sum()),
                                 recessed_positive_flags=int(flags[rel>t].sum())) for t in config.thresholds])
    return result


def analyze(folder,base_folder,config,base_report):
    manifest=read(folder/"manifest.json")
    index=verify_index(folder,manifest["cavity_index_sha256"])
    report=read(folder/"report.json")
    up=read(folder/"upstream-summary.json")
    result=dict(source_job=TEST1_JOB,test2_job=manifest["job_id"],test2_revision=manifest["revision"],
                upstream_complete=up["complete"],missing=up["missing"],errors=up["errors"])
    match={}
    for name,fields in (("input",("pixel_sha256",)),("preprocess",("pixel_sha256",)),
                        ("condition_512",("conditioning",)),("condition_1024",("conditioning",)),
                        ("sparse_structure",("coords",)),("shape_low",("coords","latent")),
                        ("shape_high",("coords","latent","decoded_resolution")),
                        ("converter_fields",("coords",)),("raw_dual_grid",("vertices","faces"))):
        a,b=stage(base_report,name),stage(report,name)
        match[name]=all(k in a and k in b and a[k]==b[k] for k in fields)
    result["baseline_fingerprints_match"]=match
    result["identity_match"]=(report["request_fingerprint"]==base_report["request_fingerprint"] and
                              report["config_sha256"]==base_report["config_sha256"] and
                              manifest["decoded_resolution"]==1536)
    result["baseline_raw_depth"]={}
    for view in config.views:
        mask=np.ones((view.size[1],view.size[0]),bool)
        a,b=load_npz(raw_file(base_folder,view.name)),load_npz(raw_file(folder,view.name))
        result["baseline_raw_depth"][view.name]=report_depth(a["depth"],b["depth"],mask)
    result["baseline_matched"]=(result["identity_match"] and all(match.values()) and all(
        v["hit_mismatch"]==0 and v["pixels_over_tolerance"]==0 for v in result["baseline_raw_depth"].values()))
    if not up["complete"]:
        save_receipt(folder/"upstream-analysis.json",result)
        return result

    def data(name):
        return load_npz(folder/up["entries"][name]["file"])
    views=windows(config)
    result["sparse_threshold_parity"]=sparse_check(data("sparse_logits")["logits"],
                                                  data("sparse_coords")["coords"],32)
    result["subdivisions"]={name:subdivision_check(data(name),entry["grid"],views)
                             for name,entry in up["entries"].items() if "_sub_" in name}
    raw,conv=data("raw_field"),data("converter")
    same_rows=np.array_equal(raw["row_ids"],conv["row_ids"]) and np.array_equal(raw["coords"][:,-3:],conv["coords"])
    result["raw_field_alignment"]=dict(exact=same_rows,
        sign_mismatch=int(((raw["raw"][:,3:6]>0)!=conv["intersected_flag"]).sum()) if same_rows else None)
    v,f,anchor,axis,complete,valid=replay_converter(conv)
    gv,gf=conv["gpu_vertices"],conv["gpu_faces"]
    result["converter"]=dict(rows=len(v),faces=len(f),native_faces=len(gf),
        vertex_max_abs=float(np.max(np.abs(v-gv))),views={})
    # Reuse the compiled Test 1 reader or compile exactly the branch source.
    lib=OLD/"libgeometry_depth.so"
    if not lib.exists():
        subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC",
                        str(t1.ROOT/"runpod/geometry_depth.cpp"),"-o",str(lib)],check=True)
    raster=DepthRaster(lib)
    actual=list(raster.layers(gv,gf,views,max_local=0))
    predicted=list(raster.layers(v,f,views,max_local=0))
    for i,view in enumerate(config.views):
        mask=np.ones((view.size[1],view.size[0]),bool)
        original=load_npz(raw_file(folder,view.name))
        ad,asecond=actual[i][:2]
        pd,psecond=predicted[i][:2]
        cpu_core=canonical(intersecting_faces(v,f,views[i]))
        gpu_core=canonical(intersecting_faces(gv,gf,views[i]))
        core=select(conv["coords"][anchor],int(conv["grid"]),[views[i]],halo=3)
        item=dict(crop_vs_native=report_depth(original["depth"],ad,mask),
                  crop_second_vs_native=report_depth(original["second"],asecond,mask),
                  cpu_vs_native_crop=report_depth(ad,pd,mask),
                  cpu_second_vs_native_crop=report_depth(asecond,psecond,mask),
                  oriented_triangles_match=bool(np.array_equal(cpu_core,gpu_core)),
                  core_candidate_quads=int(core.sum()),missing_neighbor_quads=int((core&~complete).sum()),
                  global_boundary_candidates=int((core&~valid).sum()),regions={})
        for region in view.regions:
            rm=view.masks()[region.name]
            item["regions"][region.name]=dict(native=measure(ad,asecond,rm,region,config.thresholds,2*view.parallel_scale/view.full_size),
                replay=measure(pd,psecond,rm,region,config.thresholds,2*view.parallel_scale/view.full_size))
        result["converter"]["views"][view.name]=item
    result["converter"]["validated"]=all(x["oriented_triangles_match"] and not x["global_boundary_candidates"] and
        all(x[key]["hit_mismatch"]==0 and x[key]["pixels_over_tolerance"]==0 for key in
            ("crop_vs_native","crop_second_vs_native","cpu_vs_native_crop","cpu_second_vs_native_crop"))
        for x in result["converter"]["views"].values())
    result["field_support"]=region_support(conv,config)
    result["limitations"]=["Parity tests observed inputs and outputs, not the correctness of learned shape.",
       "Projected cell support and raw logit signs cannot alone prove the intended physical cavity.",
       "A failed crop, parity or baseline gate is inconclusive; do not infer a root cause from it.",
       "No remeshing intervention or learned-model fix is tested here."]
    save_receipt(folder/"upstream-analysis.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("submit","resume","analyze"))
    parser.add_argument("--test1",type=Path,default=OLD/TEST1_ATTEMPT)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    config,params,base_report=baseline(args.test1)
    if args.action=="submit":
        preflight()
    if args.action!="analyze":
        t1.OUT=OUT
        t1.run(args.action,config,params,stage(base_report,"serialized_glb")["views"])
    receipt=read(OUT/"job-receipt.json")
    folders=[p.parent for p in OUT.glob("*/manifest.json") if read(p)["job_id"]==receipt["client_job_id"]]
    check(len(folders)==1,"Expected one fetched Test 2 attempt")
    folder=folders[0]
    result=analyze(folder,args.test1,config,base_report)
    archive=OUT/(folder.name+"-test2.zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for path in folder.iterdir():
            if path.is_file() and path.suffix in (".json",".jsonl",".npz",".png",".csv",".txt"):
                z.write(path,path.name)
        z.write(OUT/"job-receipt.json","job-receipt.json")
    print("Test 2 evidence:",archive,"matched:",result["baseline_matched"],
          "upstream complete:",result["upstream_complete"],
          "converter parity:",result.get("converter",{}).get("validated"))


if __name__=="__main__":
    main()
