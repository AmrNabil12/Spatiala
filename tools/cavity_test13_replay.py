"""Verify Test 13 evidence and reuse the locally applied Test 12 CPU extractor."""
import argparse,hashlib,io,json,re,time,zipfile
from pathlib import Path
import numpy as np
from runpod.dc_neighborhoods import verify_stars,require,complete_neighborhood
from runpod.dc_components import cell_components,classify_arcs

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"output/cavity-test13"


def load(path):
    with zipfile.ZipFile(path) as z:
        require(len(z.namelist())==len(set(z.namelist())),"Duplicate archive names")
        ib=z.read("index.json")
        idx=json.loads(ib)
        m=json.loads(z.read("diagnostic-manifest.json"))
        require(m["index_sha256"]==hashlib.sha256(ib).hexdigest(),"Index mismatch")
        require(len(idx)<=512 and sum(x["bytes"] for x in idx.values())<=256*1024**2,"Evidence budget exceeded")
        for k,item in idx.items():
            require(re.fullmatch(r"[a-zA-Z0-9_-]+\.(?:json|npz|png|txt)",k) is not None,"Invalid indexed name")
            a=z.read(k)
            require(len(a)==item["bytes"] and hashlib.sha256(a).hexdigest()==item["sha256"],"Checksum mismatch: "+k)
        r=json.loads(z.read("report.json"))
        require(r["complete"] and m["complete"] and r["outcome"]==m["outcome"]=="matched_dc_neighborhood_capture_completed"
                and r["job_id"]==m["job_id"] and r["attempt_id"]==m["attempt_id"]
                and r["request_fingerprint"]==m["request_fingerprint"] and r["revision"]==m["revision"]
                and r["source_index_sha256"]==m["source_index_sha256"],"Unexpected capture identity")
        result={}
        for label in ("original","narrow"):
            arrays=[]
            for name in ("closure-stencils","target-defects","population"):
                with np.load(io.BytesIO(z.read(label+"-"+name+".npz")),allow_pickle=False) as a:
                    arrays.append({k:a[k] for k in a.files})
            result[label]=arrays
        return m,r,result


def evaluate_capture(s,d,pop,band,expected):
    # Test 12 is an intentionally local-only patch already applied by the user.
    # Import lazily so repo CI does not depend on untracked Test 12 files.
    from tools.cavity_test12 import evaluate
    cells,origins,axes=complete_neighborhood(d)
    require(np.array_equal(cells,s["cells"]) and np.array_equal(origins,s["target_star_origins"])
            and np.array_equal(axes,s["target_star_axes"]),"Closure does not match target neighborhoods")
    require(verify_stars(cells,s["values"],origins,axes)==expected["verified_complete_target_stars"],"Target star verification mismatch")
    graph=cell_components(s["values"])
    for k,v in graph.items():
        require(np.array_equal(v,s[k]),"Graph mismatch: "+k)
    arcs=classify_arcs(d,cells,s["cell_rows"],s["values"],graph)
    for k,v in arcs.items():
        require(np.array_equal(v,s[k]),"Arc mismatch: "+k)
    chosen=s["source_defect_rows"]
    require(len(chosen)==len(d["axes"]) and np.all(chosen>=0) and np.all(chosen<len(pop["classification"]))
            and len(np.unique(chosen))==len(chosen),"Invalid selected rows")
    require(np.array_equal(pop["classification"][chosen],arcs["classification"]) and
            np.array_equal(pop["determinant"][chosen],arcs["determinant"]),"Population/closure classification mismatch")
    parallel=int(np.sum(pop["classification"]==0))
    require(parallel==int(np.sum(arcs["classification"]==0))==expected["total_parallel"],"Parallel target omitted")
    # Do not silently perturb exact zero samples, which Test 12 cannot handle.
    if np.any(graph["zero_corner"]) or np.any(arcs["classification"]<0):
        return dict(outcome="blocked_zero_corner_or_unresolved",zero_corner_cells=int(graph["zero_corner"].sum()),
                    selected_unresolved=int(np.sum(arcs["classification"]<0)),capture=expected)
    result=evaluate(s,d,band)
    require(result["defect_faces_fully_observed"]==len(d["axes"]) and
            result["parallel_cases_fully_observed"]==parallel,"Incomplete selected neighborhood reconstruction")
    result["outcome"]="selected_neighborhood_reconstruction_completed"
    result["capture"]=expected
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    candidates=sorted(OUT.glob("*-test13.zip"))
    if args.source is None:
        require(len(candidates)==1,"Specify --source with exact Test 13 archive")
        args.source=candidates[0]
    m,r,arrays=load(args.source)
    start=time.monotonic()
    report=dict(source_index_sha256=m["index_sha256"],source_job_id=m["job_id"],
                source_attempt_id=m["attempt_id"],variants={},limitations=[
                    "Selected complete neighborhoods only; open patch boundaries expected.",
                    "Same CPU component/arc fan as Test 12; mean-crossing vertices and float64-to-float32 world transform are not native numerical parity.",
                    "No full mesh, vertex-link/collision certificate, cavity-depth or texture validation."])
    for label,(s,d,pop) in arrays.items():
        row=next(x for x in r["stages"] if x["stage"]==label+"_raw")
        report["variants"][label]=evaluate_capture(s,d,pop,1. if label=="original" else .5,row["neighborhood_capture"])
        print("Test 13 CPU",label,json.dumps(report["variants"][label],indent=2),flush=True)
    report["seconds"]=time.monotonic()-start
    out=args.output or OUT/time.strftime("replay-%Y%m%d-%H%M%S")
    out.mkdir(parents=True,exist_ok=False)
    p=out/"report.json"
    p.write_text(json.dumps(report,indent=2),encoding="utf-8")
    (out/"index.json").write_text(json.dumps({"report.json":dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())},indent=2),encoding="utf-8")
    with zipfile.ZipFile(out.with_suffix(".zip"),"w",zipfile.ZIP_DEFLATED) as z:
        for name in ("report.json","index.json"):
            z.write(out/name,name)
    print("Test 13 CPU evidence:",out.with_suffix(".zip"),flush=True)


if __name__=="__main__":
    main()
