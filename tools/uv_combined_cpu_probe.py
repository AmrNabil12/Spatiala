"""Combine validated P4 native candidates, compare against an otherwise stock build.
CPU only; no worker build or deployment. The optional notification handshake is
isolated from the previously tested selective-wake policy.
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

import uv_native_cpu_probe as prior
import uv_packing_cpu_probe as packing
import uv_chart_scheduler_cpu_probe as scheduler

MODES=("stock","combined","combined-notify")
def baseline(text):
    # Same thread-count control as candidate, but do not alter stock tasks or packing.
    if text.count("std::thread::hardware_concurrency()")!=6: raise ValueError("thread count anchors")
    text=text.replace("std::thread::hardware_concurrency()","p4HardwareThreads()")
    anchor="#if XA_MULTITHREADED\nclass TaskScheduler"
    return "#include <cstdlib>\n"+prior.replace_one(text,anchor, """static uint32_t p4HardwareThreads()
{
    static const uint32_t n = [] {
        const char *value = std::getenv("P4_NATIVE_THREADS");
        return value ? (uint32_t)std::strtoul(value, nullptr, 10) : std::thread::hardware_concurrency();
    }();
    return n;
}
"""+anchor)

def combined(text):
    # Compose exact independently tested source transformations. The scheduler
    # patcher expects to apply the shared base transformation first; reuse the
    # packing patch, which already includes that same transformation.
    common=prior.patch_source
    try:
        prior.patch_source=packing.patch_packing
        # Avoid recursive call from packing.patch_packing to prior.patch_source.
        def compose(src):
            prior.patch_source=common
            try: return packing.patch_packing(src)
            finally: prior.patch_source=compose
        prior.patch_source=compose
        return scheduler.patch(text)
    finally:
        prior.patch_source=common

def notify(text):
    # New independent candidate: the worker mutex protects the predicate and
    # sleep transition, not the entire time spent executing tasks. A submitter
    # can safely signal without blocking on a worker executing a nested group.
    def sub(a,b):
        nonlocal text
        text=prior.replace_one(text,a,b)
    sub("\t\t\tworker.wakeup = true;\n\t\t\tworker.cv.notify_one();\n\t\t\tif (worker.thread->joinable())",
        "\t\t\tnotifyWorker(worker);\n\t\t\tif (worker.thread->joinable())")
    sub("\t\t\tworker.wakeup = true;\n\t\t\tworker.cv.notify_one();\n\t\t} else {",
        "\t\t\tnotifyWorker(worker);\n\t\t} else {")
    sub("\t\t\t\tm_workers[i].wakeup = true;\n\t\t\t\tm_workers[i].cv.notify_one();",
        "\t\t\t\tnotifyWorker(m_workers[i]);")
    sub("\tTaskGroup *m_groups;\n\tArray<Worker> m_workers;", """\tstatic void notifyWorker(Worker &worker)
    {
        {
            std::lock_guard<std::mutex> guard(worker.mutex);
            worker.wakeup = true;
        }
        worker.cv.notify_one();
    }

\tTaskGroup *m_groups;
\tArray<Worker> m_workers;""")
    sub("\t\t\tworker->wakeup = false;\n\t\t\tfor (;;) {",
        "\t\t\tworker->wakeup = false;\n\t\t\tlock.unlock();\n\t\t\tfor (;;) {")
    sub("\t\t\t\ttask->func(group->userData, task->userData);\n\t\t\t\tgroup->ref--;\n\t\t\t}\n\t\t}\n\t}\n};",
        "\t\t\t\ttask->func(group->userData, task->userData);\n\t\t\t\tgroup->ref--;\n\t\t\t}\n\t\t\tlock.lock();\n\t\t}\n\t}\n};")
    return text

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--size",type=int,required=True)
    p.add_argument("--workload",choices=["grid","mixed"],default="mixed")
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--options",choices=["default","fixed","block","no-rotate"],default="default")
    p.add_argument("--repeats",type=int,default=2)
    a=p.parse_args()
    if a.size<1 or a.repeats<2 or not 2<=a.threads<=128:p.error("invalid settings")
    native=a.source.resolve()/"third_party/xatlas"
    if prior.sha(native/"xatlas.cpp")!=packing.SOURCE_SHA: raise RuntimeError("upstream hash mismatch")
    raw=(native/"xatlas.cpp").read_text()
    optimized=combined(raw)
    sources={"stock":baseline(raw),"combined":optimized,"combined-notify":notify(optimized)}
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    rows=[];failures=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);hp=tmp/"probe.cpp";hp.write_text(packing.harness())
        binaries={}
        for mode,source in sources.items():
            cpp=tmp/(mode+".cpp");cpp.write_text(source);binary=tmp/mode
            subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-pthread","-I",str(native),
                            str(cpp),str(hp),"-o",str(binary)],check=True)
            binaries[mode]=binary
        for rep in range(a.repeats):
            for mode in (MODES if rep%2==0 else MODES[::-1]):
                label=f"{a.workload}-{a.size}-t{a.threads}-{a.options}-r{rep}-{mode}"
                op=tmp/"atlas.bin";op.unlink(missing_ok=True)
                env=dict(os.environ,P4_NATIVE_THREADS=str(a.threads),P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",
                         P4_SCHED_POLICY="top",P4_PACK_MODE="combined")
                env.pop("P4_PROFILE",None)
                try:
                    cp=subprocess.run([str(binaries[mode]),str(a.size),str(op),a.workload,a.options],env=env,
                                      capture_output=True,text=True,timeout=300)
                    (out/(label+".log")).write_text(cp.stdout+"\n"+cp.stderr)
                    cp.check_returncode()
                    line=next(x for x in cp.stdout.splitlines() if x.startswith("P4_JSON "))
                    row=json.loads(line[8:]);row.update(mode=mode,repeat=rep,sha256=prior.sha(op))
                    rows.append(row);print("P4_COMBINED_ROW "+json.dumps(row),flush=True)
                except Exception as exc:
                    failures.append({"label":label,"error":str(exc)});print("FAILED "+label+" "+str(exc),flush=True)
    stock={r["sha256"] for r in rows if r["mode"]=="stock"}
    summary={"workload":a.workload,"size":a.size,"threads":a.threads,"options":a.options,
             "cpu_count":os.cpu_count(),"modes":{}}
    for mode in MODES:
        group=[r for r in rows if r["mode"]==mode]
        exact=len(stock)==1 and len(group)==a.repeats and {r["sha256"] for r in group}==stock
        summary["modes"][mode]={"exact":exact,"runs":len(group),
             **{k:statistics.median(r[k] for r in group) for k in ("submission_s","compute_s","pack_s") if group}}
        if not exact:failures.append({"mode":mode,"error":"Output mismatch or incomplete run"})
    print("P4_COMBINED_SUMMARY "+json.dumps(summary),flush=True)
    (out/"results.json").write_text(json.dumps({"summary":summary,"rows":rows,"failures":failures},indent=2))
    return int(bool(failures))
if __name__=="__main__":raise SystemExit(main())
