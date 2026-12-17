"""P32 exact ordered boundary frontier reuse for native chart validation."""
import argparse,json,os,statistics,subprocess,tempfile
from pathlib import Path
import uv_native_cpu_probe as prior
import uv_packing_cpu_probe as packing
import uv_grid_reuse_cpu_probe as grid
import uv_tail_cpu_probe as tail

def patch(raw):
    s=grid.runtime_patch(raw)
    start=s.index("struct ClusteredCharts\n");end=s.index("struct ChartGeneratorType",start)
    sec=s[start:end]
    def one(a,b):
        nonlocal sec
        sec=prior.replace_one(sec,a,b)
    one("\t\tArray<uint32_t> failedPlanarRegions;",
        """        std::vector<uint32_t> p32Boundary;
        uint32_t p32BoundaryFaceCount=0;
\t\tArray<uint32_t> failedPlanarRegions;""")
    one("\t\t\tchart->faces.clear();\n\t\t\tchart->candidates.clear();",
        "\t\t\tchart->faces.clear();\n            chart->p32Boundary.clear(); chart->p32BoundaryFaceCount=0;\n\t\t\tchart->candidates.clear();")
    one("bool isChartParameterizationValid(const Chart *chart)","bool isChartParameterizationValid(Chart *chart, uint32_t oldFaceCount)")
    old="""\t\tm_boundaryGrid.reset(m_texcoords);
\t\tfor (uint32_t i = 0; i < faceCount; i++) {
\t\t\tconst uint32_t f = chart->faces[i];
\t\t\tfor (uint32_t j = 0; j < 3; j++) {
\t\t\t\tconst uint32_t edge = f * 3 + j;
\t\t\t\tif (isChartBoundaryEdge(chart, edge))
\t\t\t\t\tm_boundaryGrid.append(edge);
\t\t\t}
\t\t}"""
    new="""        static const bool reuse=[] {const char *v=std::getenv("P32_BOUNDARY_FRONTIER");return v && v[0]=='1';}();
        const bool eligible=reuse && faceCount>=128;
        m_boundaryGrid.reset(m_texcoords);
        if (eligible) {
            m_p32TrialBoundary.clear();
            uint32_t first=0;
            // The old chart is unchanged except for faces appended at its end.
            // Prior internal edges can never become exterior during growth.
            // Keep edge insertion order and all original intersection checks.
            if (oldFaceCount>0 && chart->p32BoundaryFaceCount==oldFaceCount) {
                for (uint32_t edge:chart->p32Boundary)
                    if (isChartBoundaryEdge(chart,edge)) m_p32TrialBoundary.push_back(edge);
                first=oldFaceCount;
            }
            for (uint32_t i=first;i<faceCount;++i) {
                const uint32_t f=chart->faces[i];
                for (uint32_t j=0;j<3;++j) {
                    const uint32_t edge=f*3+j;
                    if (isChartBoundaryEdge(chart,edge)) m_p32TrialBoundary.push_back(edge);
                }
            }
            // Optional development oracle verifies exact list before every query.
            if (std::getenv("P32_VERIFY_FRONTIER")) {
                size_t k=0;
                for(uint32_t i=0;i<faceCount;++i)
                    for(uint32_t j=0;j<3;++j) {
                        uint32_t edge=chart->faces[i]*3+j;
                        if (isChartBoundaryEdge(chart,edge)) {
                            if (k>=m_p32TrialBoundary.size() || edge!=m_p32TrialBoundary[k++]) std::abort();
                        }
                    }
                if (k!=m_p32TrialBoundary.size()) std::abort();
            }
            for(uint32_t edge:m_p32TrialBoundary) m_boundaryGrid.append(edge);
        } else {
"""+old.replace("\t\tm_boundaryGrid.reset(m_texcoords);\n","")+"""
        }"""
    one(old,new)
    one("\t\tif (intersection)\n\t\t\treturn false;\n\t\treturn true;",
        """\t\tif (intersection)
\t\t\treturn false;
        // Commit only after success; a failed face addition or merge rolls
        // back its faces and must not replace the previous boundary cache.
        if (eligible) {
            chart->p32Boundary.swap(m_p32TrialBoundary);
            chart->p32BoundaryFaceCount=faceCount;
        }
\t\treturn true;""")
    one("if (!isChartParameterizationValid(chart))","if (!isChartParameterizationValid(chart,oldFaceCount))")
    one("if (!isChartParameterizationValid(owner))","if (!isChartParameterizationValid(owner,oldOwnerFaceCount))")
    one("\tArray<Vector2> m_texcoords;","\tArray<Vector2> m_texcoords;\n    std::vector<uint32_t> m_p32TrialBoundary;")
    return s[:start]+sec+s[end:]

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--threads",type=int,default=4);a=p.parse_args()
    native=a.source/"third_party/xatlas";assert prior.sha(native/"xatlas.cpp")==packing.SOURCE_SHA
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);(d/"xatlas.cpp").write_text(patch((native/"xatlas.cpp").read_text()));(d/"probe.cpp").write_text(tail.harness())
        subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-pthread","-I",str(native),str(d/"xatlas.cpp"),str(d/"probe.cpp"),"-o",str(d/"probe")],check=True)
        for workload,n in (("mixed",8192),("tail",8192)):
            rows=[];ref=None
            for mode in ("stock","frontier","frontier","stock","oracle"):
                env=dict(os.environ,P4_NATIVE_THREADS=str(a.threads),P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",P4_SCHED_POLICY="top",P4_PACK_MODE="combined",P21_GRID_REUSE="1",P21_CHART_WAKE_ALL="1",P32_BOUNDARY_FRONTIER=str(int(mode!="stock")))
                if mode=="oracle":env["P32_VERIFY_FRONTIER"]="1"
                else:env.pop("P32_VERIFY_FRONTIER",None)
                out=d/"atlas.bin";out.unlink(missing_ok=True)
                cp=subprocess.run([str(d/"probe"),str(n),str(out),workload,"default"],env=env,capture_output=True,text=True,timeout=180)
                if cp.returncode:print(cp.stdout,cp.stderr);cp.check_returncode()
                row=json.loads(next(l[8:] for l in cp.stdout.splitlines() if l.startswith("P4_JSON ")));row.update(mode=mode,sha256=prior.sha(out))
                if ref is None:ref=row["sha256"]
                assert row["sha256"]==ref;rows.append(row)
            print("P32_SUMMARY "+json.dumps({"workload":workload,"threads":a.threads,"exact":True,"oracle_passed":True,"stock":statistics.median(r["compute_s"] for r in rows if r["mode"]=="stock"),"frontier":statistics.median(r["compute_s"] for r in rows if r["mode"]=="frontier")}),flush=True)
if __name__=="__main__":main()
