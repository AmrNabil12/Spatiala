"""P18 native UV tail study: same atlas algorithm, isolate nested task scheduling.
Synthetic stress only: not the original pre-UV chart arrays.
"""
import argparse, os, json, statistics, subprocess, tempfile, re
from pathlib import Path
import uv_native_cpu_probe as prior
import uv_packing_cpu_probe as packing
import uv_combined_cpu_probe as combined

def patch(src):
    src=combined.notify(combined.combined(src))
    # One-task nested groups can run directly on their parent thread.
    # No change to mesh submission order or output indexing.
    def one(a,b):
        nonlocal src
        src=prior.replace_one(src,a,b)
    one("static void runCreateAndParameterizeChartTask(void *groupUserData, void *taskUserData)\n{",
        """static bool p18InlineSingle()
{
    const char *s = std::getenv("P18_INLINE_SINGLE");
    return s && s[0]=='1';
}
static void runCreateAndParameterizeChartTask(void *groupUserData, void *taskUserData)
{""")
    one("task.func = runCreateAndParameterizeChartTask;\n\t\t\ttaskScheduler->run(taskGroup, task);",
        """task.func = runCreateAndParameterizeChartTask;
            if (p18InlineSingle() && chartCount == 1)
                task.func(&groupArgs, task.userData);
            else
                taskScheduler->run(taskGroup, task);""")
    one("task.func = runChartGroupComputeChartsTask;\n\t\t\tgroupArgs->taskScheduler->run(taskGroup, task);",
        """task.func = runChartGroupComputeChartsTask;
            if (p18InlineSingle() && chartGroupCount == 1)
                task.func(&taskGroupArgs, task.userData);
            else
                groupArgs->taskScheduler->run(taskGroup, task);""")
    # A group with no queued tasks can park instead of consuming CPU time
    # yielding while another worker finishes the final task. The worker still
    # executes all queued tasks before waiting. Last-task notification uses
    # the same mutex as the wait predicate, so no lost notification.
    one("static void notifyWorker(Worker &worker)", """static bool parkWait()
    {
        const char *s = std::getenv("P18_PARK_WAIT");
        return s && s[0]=='1';
    }
    static void finishTask(TaskGroup &group)
    {
        if (group.ref.fetch_sub(1)==1 && parkWait()) {
            std::lock_guard<std::mutex> guard(group.doneMutex);
            group.done.notify_all();
        }
    }
    static void notifyWorker(Worker &worker)""")
    one("std::atomic<uint32_t> ref; // Increment when a task is enqueued, decrement when a task finishes.",
        "std::atomic<uint32_t> ref; // Increment when a task is enqueued, decrement when a task finishes.\n        std::mutex doneMutex;\n        std::condition_variable done;")
    one("task->func(group.userData, task->userData);\n\t\t\tgroup.ref--;",
        "task->func(group.userData, task->userData);\n            finishTask(group);")
    one("task->func(group->userData, task->userData);\n\t\t\t\tgroup->ref--;",
        "task->func(group->userData, task->userData);\n                finishTask(*group);")
    one("while (group.ref > 0)\n\t\t\tstd::this_thread::yield();",
        """if (parkWait()) {
            std::unique_lock<std::mutex> lock(group.doneMutex);
            group.done.wait(lock, [&]{ return group.ref.load()==0; });
        } else {
            while (group.ref > 0)
                std::this_thread::yield();
        }""")
    return src

def harness():
    s=packing.harness()
    # Deliberately heterogeneous chart workloads: many tiny charts and several
    # high-face-count curved or folded grids, with exact same input in all modes.
    s=prior.replace_one(s,'const bool mixed=workload=="mixed";','const bool mixed=workload!="grid";')
    s=prior.replace_one(s,"        std::vector<float> v;\n        std::vector<uint32_t> f;",
        """        bool heavy = workload=="tail" && i%2048==0;
        if (heavy) { nx=48+(i/2048)%3*16; ny=nx; desired=nx*ny; }
        std::vector<float> v;
        std::vector<uint32_t> f;""")
    s=prior.replace_one(s,"v.push_back(float((i+x*7+y*11)%9)*0.006f);",
        """v.push_back(heavy ? 3.0f*std::sin(float(x)*0.13f)*std::cos(float(y)*0.19f)
                    : float((i+x*7+y*11)%9)*0.006f);""")
    return s

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--size",type=int,default=32768)
    p.add_argument("--workload",choices=["mixed","tail"],default="tail")
    p.add_argument("--repeats",type=int,default=2)
    a=p.parse_args()
    native=a.source/"third_party/xatlas"
    assert prior.sha(native/"xatlas.cpp")==packing.SOURCE_SHA
    raw=(native/"xatlas.cpp").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp); hp=tmp/"probe.cpp";hp.write_text(harness())
        # All candidates same native source; stock original is independent.
        for name,src in (("stock",combined.baseline(raw)),("candidate",patch(raw))):
            cpp=tmp/(name+".cpp");cpp.write_text(src)
            subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-pthread","-I",str(native),str(cpp),str(hp),"-o",str(tmp/name)],check=True)
        modes=["stock","accepted","inline","park","both","capped"]
        rows=[];ref=None
        for rep in range(a.repeats):
            for mode in modes if rep%2==0 else modes[::-1]:
                env=dict(os.environ,P4_NATIVE_THREADS=str(min(a.threads,8) if mode=="capped" else a.threads),
                    P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",P4_SCHED_POLICY="top",P4_PACK_MODE="combined",
                    P18_INLINE_SINGLE=str(int(mode in ("inline","both"))),
                    P18_PARK_WAIT=str(int(mode in ("park","both"))))
                env.pop("P4_PROFILE",None)
                op=tmp/"atlas.bin";op.unlink(missing_ok=True)
                cp=subprocess.run([str(tmp/("stock" if mode=="stock" else "candidate")),str(a.size),str(op),a.workload,"default"],
                    env=env,capture_output=True,text=True,timeout=240)
                if cp.returncode:print(cp.stdout,cp.stderr,flush=True);cp.check_returncode()
                row=json.loads(next(l[8:] for l in cp.stdout.splitlines() if l.startswith("P4_JSON ")))
                row.update(mode=mode,repeat=rep,sha256=prior.sha(op))
                if ref is None:ref=row["sha256"]
                row["exact"]=row["sha256"]==ref
                rows.append(row);print("P18_ROW "+json.dumps(row),flush=True)
        summary={mode:{**{k:statistics.median(r[k] for r in rows if r["mode"]==mode) for k in ("submission_s","join_s","compute_s","pack_s")},
            "exact":all(r["exact"] for r in rows if r["mode"]==mode)} for mode in modes}
        print("P18_SUMMARY "+json.dumps({"threads":a.threads,"size":a.size,"workload":a.workload,"cpu_affinity":len(os.sched_getaffinity(0)),"results":summary}),flush=True)
        if not all(r["exact"] for r in rows):raise RuntimeError("output mismatch; reject candidates")
if __name__=="__main__":main()
