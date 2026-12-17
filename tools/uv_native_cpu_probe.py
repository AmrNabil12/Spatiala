"""CPU-only xatlas native scheduler experiment; never modifies the worker image.
Usage: python tools/uv_native_cpu_probe.py --source /path/to/CuMesh --out /tmp/p4-results
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

UPSTREAM = "12289e1062f0603f2f0d0771b02e1395d247f26f"
REFERENCE_HASHES = {
    "cumesh/cumesh.py": "2d1bc2dce13fd98b215a23f470f2204a38568bf9c71103b63dee9c628f452bfd",
    "cumesh/xatlas.py": "8037a14863022df74079e6e48cdb916d7d86741f1166d9398e87391aef0a9f32",
}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def replace_one(text, old, new):
    count = text.count(old)
    if count != 1:
        raise ValueError(f"Unexpected source: expected one anchor, got {count}: {old[:120]}")
    return text.replace(old, new, 1)

def patch_source(text):
    # Exact same scheduler and packing code in both modes. A fixed per-process
    # thread count is a benchmark control, not a proposed production change.
    marker = "#if XA_MULTITHREADED\nclass TaskScheduler"
    count = text.count("std::thread::hardware_concurrency()")
    if count != 6:
        raise ValueError(f"Unexpected thread count anchors: {count}")
    text = text.replace("std::thread::hardware_concurrency()", "p4HardwareThreads()")
    text = replace_one(text, marker, """static uint32_t p4HardwareThreads()
{
    static const uint32_t n = [] {
        const char *value = std::getenv("P4_NATIVE_THREADS");
        return value ? (uint32_t)std::strtoul(value, nullptr, 10) : std::thread::hardware_concurrency();
    }();
    return n;
}
static bool p4SafeQueue()
{
    static const bool enabled = [] {
        const char *value = std::getenv("P4_SAFE_QUEUE");
        return value && value[0] == '1' && value[1] == 0;
    }();
    return enabled;
}
static bool p4WakeOne()
{
    static const bool enabled = [] {
        const char *value = std::getenv("P4_WAKE_ONE");
        return value && value[0] == '1' && value[1] == 0;
    }();
    return enabled;
}
""" + marker)
    text = "#include <cstdlib>\n" + text
    text = replace_one(text, "void run(TaskGroupHandle handle, const Task &task)", "void run(TaskGroupHandle handle, const Task &task, bool wakeOne = false)")
    text = replace_one(text, "void run(TaskGroupHandle handle, Task task)", "void run(TaskGroupHandle handle, Task task, bool wakeOne = false)")
    text = replace_one(text, "\tuint32_t m_maxGroups;", "\tuint32_t m_maxGroups;\n\tuint32_t m_nextAddMeshWorker = 0;")
    original = """\t\t// Wake up a worker to run this task.
\t\tfor (uint32_t i = 0; i < m_workers.size(); i++) {
\t\t\tm_workers[i].wakeup = true;
\t\t\tm_workers[i].cv.notify_one();
\t\t}"""
    candidate = """\t\t// P4 experimental policy: only AddMesh requests selective wakeup.
\t\tif (wakeOne && !m_workers.isEmpty()) {
\t\t\tWorker &worker = m_workers[m_nextAddMeshWorker++ % m_workers.size()];
\t\t\tworker.wakeup = true;
\t\t\tworker.cv.notify_one();
\t\t} else {
\t\t\tfor (uint32_t i = 0; i < m_workers.size(); i++) {
\t\t\t\tm_workers[i].wakeup = true;
\t\t\t\tm_workers[i].cv.notify_one();
\t\t\t}
\t\t}"""
    text = replace_one(text, original, candidate)
    text = replace_one(text, "ctx->taskScheduler->run(ctx->addMeshTaskGroup, task);",
                       "ctx->taskScheduler->run(ctx->addMeshTaskGroup, task, internal::p4WakeOne());")
    # Independent candidate for two pre-existing task-publication hazards:
    # increment the pending count before unlock, and copy the task under the
    # lock instead of retaining an address into a growable queue.
    text = replace_one(text, "\t\tgroup.queue.push_back(task);\n\t\tgroup.queueLock.unlock();\n\t\tgroup.ref++;",
        "\t\tgroup.queue.push_back(task);\n\t\tif (p4SafeQueue()) group.ref++;\n\t\tgroup.queueLock.unlock();\n\t\tif (!p4SafeQueue()) group.ref++;")
    text = replace_one(text, "\t\t\tTask *task = nullptr;\n\t\t\tgroup.queueLock.lock();",
        "\t\t\tTask localTask;\n\t\t\tTask *task = nullptr;\n\t\t\tgroup.queueLock.lock();")
    text = replace_one(text, "if (group.queueHead < group.queue.size())\n\t\t\t\ttask = &group.queue[group.queueHead++];",
        "if (group.queueHead < group.queue.size()) {\n\t\t\t\tif (p4SafeQueue()) { localTask = group.queue[group.queueHead++]; task = &localTask; }\n\t\t\t\telse task = &group.queue[group.queueHead++];\n\t\t\t}")
    text = replace_one(text, "\t\t\t\tTask *task = nullptr;\n\t\t\t\tfor (uint32_t i = 0; i < scheduler->m_maxGroups; i++)",
        "\t\t\t\tTask localTask;\n\t\t\t\tTask *task = nullptr;\n\t\t\t\tfor (uint32_t i = 0; i < scheduler->m_maxGroups; i++)")
    text = replace_one(text, "task = &group->queue[group->queueHead++];",
        "if (p4SafeQueue()) { localTask = group->queue[group->queueHead++]; task = &localTask; }\n\t\t\t\t\t\telse task = &group->queue[group->queueHead++];")
    return text

HARNESS = r'''
#include "xatlas.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace xa = cumesh_xatlas;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
template <typename T> void save(std::ofstream &o, T v) {
    o.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const uint32_t n = (uint32_t)std::strtoul(argv[1], nullptr, 10);
    auto *atlas = xa::Create();
    if (!atlas) return 2;
    const auto t0 = Clock::now();
    // Deterministic, varied small triangulated surface patches. Mesh arrays
    // have the same lifetime contract as CuMesh's native AddMesh binding.
    for (uint32_t i=0; i<n; ++i) {
        const uint32_t nx=2+(i%5), ny=2+((i/5)%4);
        std::vector<float> v;
        std::vector<uint32_t> f;
        for (uint32_t y=0; y<ny; ++y)
            for (uint32_t x=0; x<nx; ++x) {
                const float sx=0.5f+float(i%17)*0.037f;
                const float sy=0.6f+float(i%13)*0.051f;
                v.push_back(float(x)*sx);
                v.push_back(float(y)*sy);
                v.push_back(float((i+x*7+y*11)%9)*0.006f);
            }
        for(uint32_t y=0;y+1<ny;++y) for(uint32_t x=0;x+1<nx;++x) {
            const uint32_t a=y*nx+x,b=a+1,c=a+nx,d=c+1;
            f.insert(f.end(),{a,b,c,b,d,c});
        }
        xa::MeshDecl m;
        m.vertexCount=(uint32_t)v.size()/3; m.vertexPositionData=v.data();
        m.vertexPositionStride=3*sizeof(float);
        m.indexCount=(uint32_t)f.size(); m.indexData=f.data();
        m.indexFormat=xa::IndexFormat::UInt32;
        if(xa::AddMesh(atlas,m)!=xa::AddMeshError::Success) throw std::runtime_error("AddMesh");
    }
    const double submission=elapsed(t0);
    auto t=Clock::now(); xa::AddMeshJoin(atlas); const double join=elapsed(t);
    t=Clock::now(); xa::ComputeCharts(atlas); const double compute=elapsed(t);
    if (std::getenv("P4_PROFILE")) xa::SetPrint(std::printf, true);
    t=Clock::now(); xa::PackCharts(atlas); const double pack=elapsed(t);
    if(atlas->meshCount!=n || !atlas->width || !atlas->height) throw std::runtime_error("atlas size");
    std::ofstream o(argv[2],std::ios::binary);
    save(o,atlas->width);save(o,atlas->height);save(o,atlas->atlasCount);
    save(o,atlas->chartCount);save(o,atlas->meshCount);save(o,atlas->texelsPerUnit);
    for(uint32_t i=0;i<atlas->meshCount;++i) {
        auto &m=atlas->meshes[i];
        save(o,m.chartCount);save(o,m.vertexCount);save(o,m.indexCount);
        if(m.indexCount%3) throw std::runtime_error("index count");
        const uint32_t sourceVertices=(2+(i%5))*(2+((i/5)%4));
        const uint32_t sourceIndices=6*(1+(i%5))*(1+((i/5)%4));
        if(m.indexCount!=sourceIndices) throw std::runtime_error("lost faces");
        for(uint32_t j=0;j<m.vertexCount;++j) {
            const auto &v=m.vertexArray[j];
            if(v.xref>=sourceVertices || !std::isfinite(v.uv[0]) || !std::isfinite(v.uv[1]))
                throw std::runtime_error("invalid vertex mapping or UV");
            save(o,v.xref);save(o,v.atlasIndex);save(o,v.chartIndex);
            save(o,v.uv[0]);save(o,v.uv[1]);
        }
        for(uint32_t j=0;j<m.indexCount;++j) {
            if(m.indexArray[j]>=m.vertexCount) throw std::runtime_error("invalid index");
            save(o,m.indexArray[j]);
        }
        for(uint32_t j=0;j<m.chartCount;++j) {
            const auto &c=m.chartArray[j];
            save(o,c.atlasIndex);save(o,c.faceCount);save(o,(uint32_t)c.type);save(o,c.material);
            for(uint32_t k=0;k<c.faceCount;++k) save(o,c.faceArray[k]);
        }
    }
    o.close(); if(!o) throw std::runtime_error("output");
    std::cout << std::setprecision(9) << "P4_JSON {\"meshes\":"<<n
        <<",\"submission_s\":"<<submission<<",\"join_s\":"<<join
        <<",\"compute_s\":"<<compute<<",\"pack_s\":"<<pack
        <<",\"width\":"<<atlas->width<<",\"height\":"<<atlas->height
        <<",\"charts\":"<<atlas->chartCount<<"}"<<std::endl;
    xa::Destroy(atlas);
}
'''

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sizes",type=int,nargs="+",default=[2048,8192])
    p.add_argument("--threads",type=int,nargs="+",default=[4,16])
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--modes", nargs="+", choices=["stock","wake-one","safe-queue","wake-one-safe"], default=["stock","wake-one"])
    p.add_argument("--profile",action="store_true")
    args=p.parse_args()
    if "stock" not in args.modes or len(set(args.modes))!=len(args.modes):
        p.error("modes must contain stock exactly once")
    if any(n<1 for n in args.sizes) or any(t<2 or t>128 for t in args.threads) or args.repeats<2:
        p.error("positive sizes, 2-128 threads, and at least two repeats required")
    src=args.source.resolve()
    revision=subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip()
    if revision!=UPSTREAM:
        raise RuntimeError("Unexpected upstream revision")
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    native=src/"third_party/xatlas"
    provenance={"upstream":revision,"native_sha256":sha(native/"xatlas.cpp"),
                "wrapper_hashes":{name:{"actual":sha(src/name),"accepted_worker":expected,
                                        "match":sha(src/name)==expected}
                                  for name,expected in REFERENCE_HASHES.items()},
                "cpu_count":os.cpu_count(),"affinity":len(os.sched_getaffinity(0))}
    print(json.dumps(provenance),flush=True)
    results=[]; failures=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        patched=tmp/"xatlas.cpp"
        patched.write_text(patch_source((native/"xatlas.cpp").read_text()))
        harness=tmp/"probe.cpp";harness.write_text(HARNESS)
        binary=tmp/"probe"
        subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-pthread"]+(["-DXA_PROFILE=1"] if args.profile else [])+["-I",str(native),
                        str(patched),str(harness),"-o",str(binary)],check=True)
        for size in args.sizes:
            for threads in args.threads:
                group=[]
                for rep in range(args.repeats):
                    for mode in (args.modes if rep%2==0 else list(reversed(args.modes))):
                        label=f"n{size}-t{threads}-r{rep}-{mode}"
                        output=tmp/"atlas.bin"
                        output.unlink(missing_ok=True)
                        env=dict(os.environ,P4_NATIVE_THREADS=str(threads),P4_WAKE_ONE=str(int(mode.startswith("wake-one"))),P4_SAFE_QUEUE=str(int(mode in ("safe-queue","wake-one-safe"))))
                        if args.profile: env["P4_PROFILE"]="1"
                        else: env.pop("P4_PROFILE",None)
                        try:
                            cp=subprocess.run([str(binary),str(size),str(output)],env=env,
                                              capture_output=True,text=True,timeout=240)
                            (out/(label+".log")).write_text(cp.stdout+"\n"+cp.stderr)
                            cp.check_returncode()
                            line=next(x for x in cp.stdout.splitlines() if x.startswith("P4_JSON "))
                            row=json.loads(line[8:]);row.update(label=label,mode=mode,threads=threads,
                                                               repeat=rep,output_sha256=sha(output))
                            results.append(row);group.append(row)
                            print(json.dumps(row),flush=True)
                            if args.profile:
                                for detail in cp.stdout.splitlines():
                                    if any(k in detail for k in ("Add charts (real):","Rasterize:","Dilate (padding):","Find location:","Blit:")):
                                        print("P4_PROFILE "+label+" "+detail.strip(),flush=True)
                        except Exception as error:
                            failures.append({"label":label,"error":str(error)})
                            print(f"FAILED {label}: {error}",flush=True)
                if len(group)==args.repeats*len(args.modes):
                    hashes={x["output_sha256"] for x in group}
                    summary={"meshes":size,"threads":threads,"exact_all_runs":len(hashes)==1}
                    for key in ("submission_s","join_s","compute_s","pack_s"):
                        summary[key]={m:statistics.median(x[key] for x in group if x["mode"]==m)
                                      for m in args.modes}
                    print("P4_SUMMARY "+json.dumps(summary),flush=True)
                    if len(hashes)!=1:
                        failures.append({"group":f"n{size}-t{threads}","error":"Native outputs not exactly equal"})
    (out/"results.json").write_text(json.dumps({"provenance":provenance,"results":results,"failures":failures},indent=2))
    return int(bool(failures))

if __name__=="__main__":
    raise SystemExit(main())
