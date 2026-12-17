"""P20 native subphase profile on the accepted xatlas code."""
import argparse, os, subprocess, tempfile, json
from pathlib import Path
import uv_native_cpu_probe as prior
import uv_packing_cpu_probe as packing
import uv_combined_cpu_probe as combined
import uv_tail_cpu_probe as tail

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);a=p.parse_args()
    native=a.source/"third_party/xatlas"
    assert prior.sha(native/"xatlas.cpp")==packing.SOURCE_SHA
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        src=combined.notify(combined.combined((native/"xatlas.cpp").read_text()))
        src="#include <algorithm>\n"+prior.replace_one(src,"insertionSort(m_potentialEdges.data(), m_potentialEdges.size());",'const char *fast=std::getenv("P20_EDGE_SORT"); if (fast && fast[0]==\'1\' && m_potentialEdges.size()>=128) std::sort(m_potentialEdges.data(),m_potentialEdges.data()+m_potentialEdges.size()); else insertionSort(m_potentialEdges.data(), m_potentialEdges.size());')
        (d/"xatlas.cpp").write_text(src)
        harness=tail.harness()
        (d/"probe.cpp").write_text(harness)
        (d/"profile.cpp").write_text(prior.replace_one(harness,"t=Clock::now(); xa::ComputeCharts(atlas);","xa::SetPrint(std::printf,true); t=Clock::now(); xa::ComputeCharts(atlas);"))
        for name,flags in (("probe",[]),("profile",["-DXA_PROFILE=1"])):
            subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-pthread"]+flags+["-I",str(native),str(d/"xatlas.cpp"),str(d/(name+".cpp")),"-o",str(d/name)],check=True)
        for workload,n in (("mixed",8192),("tail",8192)):
            ref=None
            for mode in ("accepted","sort","sort","accepted","profile"):
                env=dict(os.environ,P4_NATIVE_THREADS="4",P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",P4_SCHED_POLICY="top",P4_PACK_MODE="combined",P20_EDGE_SORT=str(int(mode=="sort")))
                out=d/"atlas.bin";out.unlink(missing_ok=True)
                cp=subprocess.run([str(d/("profile" if mode=="profile" else "probe")),str(n),str(out),workload,"default"],env=env,capture_output=True,text=True,timeout=180)
                cp.check_returncode()
                row=json.loads(next(l[8:] for l in cp.stdout.splitlines() if l.startswith("P4_JSON ")))
                row.update(workload=workload,mode=mode,sha256=prior.sha(out))
                if ref is None:ref=row["sha256"]
                assert row["sha256"]==ref
                print("P20_ROW "+json.dumps(row),flush=True)
                if mode=="profile":
                    for line in cp.stdout.splitlines():
                        if any(k in line for k in ("Build atlas:","Planar charts:","Clustered charts:","Place seeds:","Boundary intersection:","Relocate seeds:","Grow:","Merge:","Fill holes:","Create chart mesh","Parameterize charts:","LSCM:","Recompute:")):
                            print("P20_PROFILE "+workload+" "+line.strip(),flush=True)
if __name__=="__main__":main()
