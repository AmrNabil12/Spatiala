"""CPU-only chart-stage scheduler policy benchmark. Exact full atlas output required."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

import uv_native_cpu_probe as prior
import uv_packing_cpu_probe as packing

MODES=("stock","addmesh-safe","top-safe","all-safe")
def patch(text):
    text=prior.patch_source(text)
    text=prior.replace_one(text,"static bool p4WakeOne()\n{", """static bool p4WakeTop()
{
    static const bool enabled = [] {
        const char *value = std::getenv("P4_SCHED_POLICY");
        return value && value[0]=='t';
    }();
    return enabled;
}
static bool p4WakeAllSelective()
{
    static const bool enabled = [] {
        const char *value = std::getenv("P4_SCHED_POLICY");
        return value && value[0]=='a';
    }();
    return enabled;
}
static bool p4WakeOne()
{""")
    text=prior.replace_one(text,"uint32_t m_nextAddMeshWorker = 0;","std::atomic<uint32_t> m_nextAddMeshWorker{0};")
    text=prior.replace_one(text,"if (wakeOne && !m_workers.isEmpty()) {","if ((wakeOne || p4WakeAllSelective()) && !m_workers.isEmpty()) {")
    text=prior.replace_one(text,"m_nextAddMeshWorker++ % m_workers.size()","m_nextAddMeshWorker.fetch_add(1,std::memory_order_relaxed) % m_workers.size()")
    for func in ("runMeshComputeChartsTask","runAddChartTask","runComputeUvMeshChartsTask"):
        import re
        pattern=r"(task\.func = "+func+r";\s*taskScheduler->run\(taskGroup, task)\);"
        text,n=re.subn(pattern,r"\1, p4WakeTop());",text)
        if n!=1: raise ValueError("Unexpected task call site: "+func)
    return text

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--size",type=int,required=True)
    p.add_argument("--workload",choices=["grid","mixed"],default="mixed")
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    a=p.parse_args()
    if a.size<1 or a.repeats<2 or not 2<=a.threads<=128 or "stock" not in a.modes: p.error("invalid settings")
    native=a.source.resolve()/"third_party/xatlas"
    if prior.sha(native/"xatlas.cpp")!=packing.SOURCE_SHA: raise RuntimeError("unexpected native source")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    rows=[];failures=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        (tmp/"xatlas.cpp").write_text(patch((native/"xatlas.cpp").read_text()))
        (tmp/"probe.cpp").write_text(packing.harness())
        binary=tmp/"probe"
        subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-pthread","-I",str(native),
                        str(tmp/"xatlas.cpp"),str(tmp/"probe.cpp"),"-o",str(binary)],check=True)
        for rep in range(a.repeats):
            for mode in (a.modes if rep%2==0 else list(reversed(a.modes))):
                label=f"{a.workload}-{a.size}-t{a.threads}-r{rep}-{mode}"
                op=tmp/"atlas.bin";op.unlink(missing_ok=True)
                policy={"stock":"none","addmesh-safe":"none","top-safe":"top","all-safe":"all"}[mode]
                env=dict(os.environ,P4_NATIVE_THREADS=str(a.threads),P4_WAKE_ONE=str(int(mode!="stock")),
                         P4_SAFE_QUEUE=str(int(mode!="stock")),P4_SCHED_POLICY=policy)
                env.pop("P4_PROFILE",None)
                try:
                    cp=subprocess.run([str(binary),str(a.size),str(op),a.workload,"default"],env=env,
                                      capture_output=True,text=True,timeout=300)
                    (out/(label+".log")).write_text(cp.stdout+"\n"+cp.stderr)
                    cp.check_returncode()
                    line=next(x for x in cp.stdout.splitlines() if x.startswith("P4_JSON "))
                    row=json.loads(line[8:]);row.update(mode=mode,repeat=rep,sha256=prior.sha(op))
                    rows.append(row);print("P4_SCHED_ROW "+json.dumps(row),flush=True)
                except Exception as exc:
                    failures.append({"label":label,"error":str(exc)});print("FAILED "+label+" "+str(exc),flush=True)
    stock={r["sha256"] for r in rows if r["mode"]=="stock"}
    summary={"workload":a.workload,"size":a.size,"threads":a.threads,"cpu_count":os.cpu_count(),"modes":{}}
    for mode in a.modes:
        group=[r for r in rows if r["mode"]==mode]
        equal=len(stock)==1 and len(group)==a.repeats and {r["sha256"] for r in group}==stock
        summary["modes"][mode]={"exact":equal,"runs":len(group),
            **{k:statistics.median(r[k] for r in group) for k in ("submission_s","compute_s","pack_s") if group}}
        if not equal: failures.append({"mode":mode,"error":"Output mismatch or incomplete run"})
    print("P4_SCHED_SUMMARY "+json.dumps(summary),flush=True)
    (out/"results.json").write_text(json.dumps({"summary":summary,"rows":rows,"failures":failures},indent=2))
    return int(bool(failures))
if __name__=="__main__":
    raise SystemExit(main())
