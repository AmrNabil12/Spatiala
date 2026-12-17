"""P21: retain exact UV boundary grid contents while avoiding repeated dense clears.
Candidate and baseline execute the same edge traversal, order and intersection math."""
import argparse,json,os,statistics,subprocess,tempfile
from pathlib import Path
import uv_native_cpu_probe as prior
import uv_packing_cpu_probe as packing
import uv_combined_cpu_probe as combined
import uv_tail_cpu_probe as tail

def patch(raw):
    s=combined.notify(combined.combined(raw))
    start=s.index("class UniformGrid2\n");end=s.index("\n};",start)+3
    section=s[start:end]
    def one(a,b):
        nonlocal section
        section=prior.replace_one(section,a,b)
    one("\t\tm_cellDataOffsets.clear();", """        if (reuseGrid()) {
            for (uint32_t cell:m_touchedCells) m_cellDataOffsets[cell]=UINT32_MAX;
            m_touchedCells.clear();
            m_gridReady=false;
        } else {
            m_cellDataOffsets.clear();
        }""")
    assert section.count("m_cellDataOffsets.isEmpty()")==3
    section=section.replace("m_cellDataOffsets.isEmpty()","!gridReady()")
    one("""\t\tm_cellDataOffsets.resize(m_gridWidth * m_gridHeight);
\t\tfor (uint32_t i = 0; i < m_cellDataOffsets.size(); i++)
\t\t\tm_cellDataOffsets[i] = UINT32_MAX;""", """        const uint32_t cells=m_gridWidth*m_gridHeight;
        if (reuseGrid()) {
            const uint32_t old=m_cellDataOffsets.size();
            if (old<cells) {
                m_cellDataOffsets.resize(cells);
                for (uint32_t i=old;i<cells;++i) m_cellDataOffsets[i]=UINT32_MAX;
            }
            m_gridReady=true;
        } else {
            m_cellDataOffsets.resize(cells);
            for (uint32_t i=0;i<m_cellDataOffsets.size();++i) m_cellDataOffsets[i]=UINT32_MAX;
        }""")
    one("""\t\t\t\tif (offset == UINT32_MAX)
\t\t\t\t\tm_cellDataOffsets[cell] = m_cellData.size();
\t\t\t\telse {""", """                if (offset == UINT32_MAX) {
                    if (reuseGrid()) m_touchedCells.push_back(cell);
                    m_cellDataOffsets[cell] = m_cellData.size();
                } else {""")
    one("\tArray<uint32_t> m_cellDataOffsets;", """    static bool reuseGrid() {
        static const bool enabled=[] { const char *s=std::getenv("P21_GRID_REUSE"); return s && s[0]=='1'; }();
        return enabled;
    }
    bool gridReady() const { return reuseGrid() ? m_gridReady : !m_cellDataOffsets.isEmpty(); }
    bool m_gridReady=false;
    std::vector<uint32_t> m_touchedCells;
\tArray<uint32_t> m_cellDataOffsets;""")
    return "#include <vector>\n"+s[:start]+section+s[end:]

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--threads",type=int,default=4);a=p.parse_args()
    native=a.source/"third_party/xatlas"
    assert prior.sha(native/"xatlas.cpp")==packing.SOURCE_SHA
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);(d/"xatlas.cpp").write_text(patch((native/"xatlas.cpp").read_text()))
        (d/"probe.cpp").write_text(tail.harness())
        subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-pthread","-I",str(native),str(d/"xatlas.cpp"),str(d/"probe.cpp"),"-o",str(d/"probe")],check=True)
        for workload,n in (("mixed",8192),("tail",8192)):
            modes=("accepted","rollback","grid","hybrid")
            rows=[];ref=None
            for rep in range(2):
                for mode in modes if rep==0 else modes[::-1]:
                    env=dict(os.environ,P4_NATIVE_THREADS=str(a.threads),P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",
                        P4_SCHED_POLICY="none" if mode in ("rollback","hybrid") else "top",P4_PACK_MODE="combined",
                        P21_GRID_REUSE=str(int(mode in ("grid","hybrid"))))
                    out=d/"atlas.bin";out.unlink(missing_ok=True)
                    cp=subprocess.run([str(d/"probe"),str(n),str(out),workload,"default"],env=env,capture_output=True,text=True,timeout=180)
                    if cp.returncode:print(cp.stdout,cp.stderr);cp.check_returncode()
                    row=json.loads(next(l[8:] for l in cp.stdout.splitlines() if l.startswith("P4_JSON ")))
                    row.update(mode=mode,sha256=prior.sha(out))
                    if ref is None:ref=row["sha256"]
                    assert row["sha256"]==ref
                    rows.append(row);print("P21_ROW "+json.dumps(row),flush=True)
            print("P21_SUMMARY "+json.dumps({"workload":workload,"threads":a.threads,"exact":True,
                "rows":{m:{k:statistics.median(r[k] for r in rows if r["mode"]==m) for k in ("submission_s","compute_s","pack_s")} for m in modes}}),flush=True)
if __name__=="__main__":main()
