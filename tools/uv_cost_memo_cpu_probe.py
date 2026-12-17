"""P25: cache repeated per-face candidate cost within one refresh; preserve duplicate order."""
import argparse,os,json,statistics,tempfile,subprocess
from pathlib import Path
import uv_native_cpu_probe as prior
import uv_packing_cpu_probe as packing
import uv_grid_reuse_cpu_probe as grid
import uv_tail_cpu_probe as tail

def patch(raw):
    s=grid.runtime_patch(raw)
    start=s.index("struct ClusteredCharts\n");end=s.index("struct ChartGeneratorType",start)
    sec=s[start:end]
    anchor="\t\t// Refresh candidates.\n\t\tchart->candidates.clear();"
    sec=prior.replace_one(sec,anchor,anchor+"""
        static const bool memoize=[] { const char *v=std::getenv("P25_COST_MEMO");return v && v[0]=='1'; }();
        const bool useMemo=memoize && faceCount>=128;
        if(useMemo) {
            const uint32_t n=m_data.mesh->faceCount();
            m_memoCosts.resize(n);
            m_memoStamp.resize(n,0);
            if(++m_memoEpoch==0) {
                std::fill(m_memoStamp.begin(),m_memoStamp.end(),0);
                m_memoEpoch=1;
            }
        }""")
    sec=prior.replace_one(sec,"const float cost = computeCost(chart, oface);","""float cost;
                if(useMemo && m_memoStamp[oface]==m_memoEpoch) cost=m_memoCosts[oface];
                else {
                    cost=computeCost(chart,oface);
                    if(useMemo) {m_memoStamp[oface]=m_memoEpoch;m_memoCosts[oface]=cost;}
                }""")
    sec=prior.replace_one(sec,"\tuint32_t m_facesLeft;","""    std::vector<float> m_memoCosts;
    std::vector<uint32_t> m_memoStamp;
    uint32_t m_memoEpoch=0;
\tuint32_t m_facesLeft;""")
    return "#include <algorithm>\n"+s[:start]+sec+s[end:]

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);a=p.parse_args()
    native=a.source/"third_party/xatlas";assert prior.sha(native/"xatlas.cpp")==packing.SOURCE_SHA
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);(d/"xatlas.cpp").write_text(patch((native/"xatlas.cpp").read_text()));(d/"probe.cpp").write_text(tail.harness())
        subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-pthread","-I",str(native),str(d/"xatlas.cpp"),str(d/"probe.cpp"),"-o",str(d/"probe")],check=True)
        for workload in ("mixed","tail"):
            ref=None;rows=[]
            for mode in ("stock","memo","memo","stock"):
                env=dict(os.environ,P4_NATIVE_THREADS="4",P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",P4_SCHED_POLICY="top",P4_PACK_MODE="combined",P21_GRID_REUSE="1",P21_CHART_WAKE_ALL="1",P25_COST_MEMO=str(int(mode=="memo")))
                out=d/"atlas.bin";out.unlink(missing_ok=True)
                cp=subprocess.run([str(d/"probe"),"8192",str(out),workload,"default"],env=env,capture_output=True,text=True,timeout=180);cp.check_returncode()
                row=json.loads(next(l[8:] for l in cp.stdout.splitlines() if l.startswith("P4_JSON ")));row.update(mode=mode,sha256=prior.sha(out))
                if ref is None:ref=row["sha256"]
                assert row["sha256"]==ref;rows.append(row)
            print("P25_SUMMARY "+json.dumps({"workload":workload,"exact":True,"stock":statistics.median(r["compute_s"] for r in rows if r["mode"]=="stock"),"memo":statistics.median(r["compute_s"] for r in rows if r["mode"]=="memo")}),flush=True)
if __name__=="__main__":main()
