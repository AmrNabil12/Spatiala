"""P19 preserve seed selection and boundary-grid list construction exactly.
Test native xatlas on a heterogeneous synthetic mesh tail, not actual GPU charts.
"""
import argparse, json, os, statistics, subprocess, tempfile
from pathlib import Path
import uv_native_cpu_probe as prior
import uv_packing_cpu_probe as packing
import uv_combined_cpu_probe as combined
import uv_tail_cpu_probe as tail

def patch(raw):
    s=combined.notify(combined.combined(raw))
    def one(a,b):
        nonlocal s
        s=prior.replace_one(s,a,b)
    s="#include <vector>\n#include <algorithm>\n#include <chrono>\n"+s
    # Only positive-area faces can win the original strict > comparison.
    # Equal areas retain smallest face index. Availability is monotone between
    # resetCharts() calls, so a cursor skips already assigned faces.
    start=s.index("struct ClusteredCharts\n");end=s.index("struct ChartGeneratorType",start)
    section=s[start:end]
    section=prior.replace_one(section,"\tvoid compute()\n\t{\n\t\tconst uint32_t faceCount = m_data.mesh->faceCount();\n\t\tm_facesLeft = 0;",
        "\tvoid compute()\n\t{\n\t\tconst uint32_t faceCount = m_data.mesh->faceCount();\n\t\tm_seedOrder.clear(); m_seedCursor=0; m_seedOrderReady=false;\n\t\tm_facesLeft = 0;")
    section=prior.replace_one(section,"\tvoid resetCharts()\n\t{","\tvoid resetCharts()\n\t{\n        m_seedCursor=0;")
    section=prior.replace_one(section,"\tuint32_t m_facesLeft;","""    std::vector<uint32_t> m_seedOrder;
    size_t m_seedCursor=0;
    bool m_seedOrderReady=false;
\tuint32_t m_facesLeft;""")
    old="""\t\tchart->seed = 0;
\t\tfloat largestArea = 0.0f;
\t\tfor (uint32_t f = 0; f < m_data.mesh->faceCount(); f++) {
\t\t\tif (m_data.isFaceInChart.get(f))
\t\t\t\tcontinue;
\t\t\tconst float area = m_planarCharts.regionArea(m_planarCharts.regionIdFromFace(f));
\t\t\tif (area > largestArea) {
\t\t\t\tlargestArea = area;
\t\t\t\tchart->seed = f;
\t\t\t}
\t\t}"""
    new="""        chart->seed = 0;
        const char *useOrder=std::getenv("P19_SEEDS");
        if (useOrder && useOrder[0]=='1' && m_data.mesh->faceCount()>=512) {
            if (!m_seedOrderReady) {
                for (uint32_t f=0;f<m_data.mesh->faceCount();++f)
                    if (m_planarCharts.regionArea(m_planarCharts.regionIdFromFace(f))>0.0f)
                        m_seedOrder.push_back(f);
                std::sort(m_seedOrder.begin(),m_seedOrder.end(),[&](uint32_t a,uint32_t b){
                    float aa=m_planarCharts.regionArea(m_planarCharts.regionIdFromFace(a));
                    float bb=m_planarCharts.regionArea(m_planarCharts.regionIdFromFace(b));
                    return aa==bb ? a<b : aa>bb;
                });
                m_seedOrderReady=true;
            }
            while (m_seedCursor<m_seedOrder.size() && m_data.isFaceInChart.get(m_seedOrder[m_seedCursor]))
                ++m_seedCursor;
            if (m_seedCursor<m_seedOrder.size()) chart->seed=m_seedOrder[m_seedCursor];
        } else {
"""+old+"""
        }"""
    section=prior.replace_one(section,old,new)
    s=s[:start]+section+s[end:]
    # Store each cell's tail temporarily. Circular links preserve head and
    # insertion order; restore the original exact chain after construction.
    start=s.index("class UniformGrid2\n");end=s.index("\n\tvoid computePotentialEdges",start)
    section=s[start:end]
    section=prior.replace_one(section,"\t\tm_cellData.reserve(edgeCount * 2);",
        """\t\tm_cellData.reserve(edgeCount * 2);
        const char *useTail=std::getenv("P19_GRID_TAIL");
        bool tail=useTail && useTail[0]=='1';
        std::vector<uint32_t> touched;""")
    old="""\t\t\t\tuint32_t offset = m_cellDataOffsets[cell];
\t\t\t\tif (offset == UINT32_MAX)"""
    section=prior.replace_one(section,old,"""                if (tail) {
                    uint32_t previous=m_cellDataOffsets[cell];
                    uint32_t current=m_cellData.size();
                    uint32_t head=current;
                    if (previous==UINT32_MAX) touched.push_back(cell);
                    else {
                        head=m_cellData[previous+1];
                        m_cellData[previous+1]=current;
                    }
                    m_cellDataOffsets[cell]=current;
                    m_cellData.push_back(edge);
                    m_cellData.push_back(head);
                    continue;
                }
"""+old)
    section=prior.replace_one(section,"\t\treturn true;\n\t}", "\t\treturn true;\n\t}") if False else section
    anchor="\t\t\t\tm_cellData.push_back(UINT32_MAX);\n\t\t\t}\n\t\t}\n\t\treturn true;"
    section=prior.replace_one(section,anchor,"""\t\t\t\tm_cellData.push_back(UINT32_MAX);
\t\t\t}
\t\t}
        if (tail) {
            for (uint32_t cell:touched) {
                uint32_t last=m_cellDataOffsets[cell];
                m_cellDataOffsets[cell]=m_cellData[last+1];
                m_cellData[last+1]=UINT32_MAX;
            }
        }
\t\treturn true;""")
    s=s[:start]+section+s[end:]
    return s

def profile(s):
    # Diagnostic-only profile, not included in benchmark speed comparisons.
    marker="struct CreateAndParameterizeChartTaskArgs\n{"
    s=prior.replace_one(s,marker,"""struct P19Timer {
        const char *phase; uint32_t mesh, faces;
        std::chrono::steady_clock::time_point start;
        P19Timer(const char *p,uint32_t m,uint32_t f):phase(p),mesh(m),faces(f),start(std::chrono::steady_clock::now()){}
        ~P19Timer(){
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if(ms>=25.0) fprintf(stderr,"P19_TASK %s %u %u %.3f\\n",phase,mesh,faces,ms);
        }
    };
"""+marker)
    s=prior.replace_one(s,"args->chart->parameterize(*groupArgs->options, groupArgs->boundaryGrid->get());",
        """{ P19Timer timer("parameterize",args->mesh->id(),args->faces.length);
        args->chart->parameterize(*groupArgs->options, groupArgs->boundaryGrid->get()); }""")
    s=prior.replace_one(s,"Chart *invalidChart = args->chart;",
        """P19Timer recomputeTimer("recompute",args->mesh->id(),args->faces.length);
        Chart *invalidChart = args->chart;""")
    s=prior.replace_one(s,"atlas.reset(mesh, options);\n\t\tatlas.compute();",
        """{ P19Timer timer("segment",m_sourceMesh->id(),mesh->faceCount());
        atlas.reset(mesh, options);
        atlas.compute(); }""")
    return s

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--size",type=int,default=16384);p.add_argument("--threads",type=int,default=4);a=p.parse_args()
    native=a.source/"third_party/xatlas"
    assert prior.sha(native/"xatlas.cpp")==packing.SOURCE_SHA
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);hp=d/"probe.cpp";hp.write_text(tail.harness())
        raw=(native/"xatlas.cpp").read_text()
        candidate=patch(raw)
        for name,source in (("bench",candidate),("profile",profile(candidate))):
            cpp=d/(name+".cpp");cpp.write_text(source)
            subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-pthread","-I",str(native),str(cpp),str(hp),"-o",str(d/name)],check=True)
        modes=("accepted","seeds","grid","both")
        rows=[];ref=None
        for rep in range(2):
            for mode in modes if rep==0 else modes[::-1]:
                env=dict(os.environ,P4_NATIVE_THREADS=str(a.threads),P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",P4_SCHED_POLICY="top",P4_PACK_MODE="combined",
                    P19_SEEDS=str(int(mode in ("seeds","both"))),P19_GRID_TAIL=str(int(mode in ("grid","both"))))
                out=d/"atlas.bin";out.unlink(missing_ok=True)
                cp=subprocess.run([str(d/"bench"),str(a.size),str(out),"tail","default"],env=env,capture_output=True,text=True,timeout=180)
                if cp.returncode:print(cp.stdout,cp.stderr,flush=True);cp.check_returncode()
                row=json.loads(next(l[8:] for l in cp.stdout.splitlines() if l.startswith("P4_JSON ")))
                row.update(mode=mode,repeat=rep,sha256=prior.sha(out))
                if ref is None:ref=row["sha256"]
                row["exact"]=row["sha256"]==ref;rows.append(row);print("P19_ROW "+json.dumps(row),flush=True)
        for mode in ("accepted","both"):
            env=dict(os.environ,P4_NATIVE_THREADS=str(a.threads),P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",P4_SCHED_POLICY="top",P4_PACK_MODE="combined",
                P19_SEEDS=str(int(mode=="both")),P19_GRID_TAIL=str(int(mode=="both")))
            cp=subprocess.run([str(d/"profile"),str(a.size),str(out),"tail","default"],env=env,capture_output=True,text=True,timeout=180)
            cp.check_returncode();assert prior.sha(out)==ref
            slow=[l.split() for l in cp.stderr.splitlines() if l.startswith("P19_TASK ")]
            slow.sort(key=lambda l:float(l[-1]),reverse=True)
            print("P19_PROFILE "+json.dumps({"mode":mode,"slow_tasks":len(slow),"top":slow[:20]}),flush=True)
        summary={m:{"compute_s":statistics.median(r["compute_s"] for r in rows if r["mode"]==m),
                    "exact":all(r["exact"] for r in rows if r["mode"]==m)} for m in modes}
        print("P19_SUMMARY "+json.dumps(summary),flush=True)
        if not all(r["exact"] for r in rows):raise RuntimeError("output mismatch")
if __name__=="__main__":main()
