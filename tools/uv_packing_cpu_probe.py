"""P4 packing-only experiment. Compare byte-exact native output on fixed meshes.
Uses existing P4 CPU harness; no GPU, worker deployment, or production changes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

import uv_native_cpu_probe as prior

MODES = ("stock", "hoist", "interior", "combined", "tuned", "combined-tuned")
SOURCE_SHA = "c800d1c8e7a19a9e8126c03c8b4993b78d586787c790ba17aea20eb25a17326c"

def patch_packing(text):
    text = prior.patch_source(text)
    start = text.index("\tbool findChartLocation_random(")
    end = text.index("\n\tvoid addChart(", start)
    old = text[start:end]
    new = old
    def sub(a,b):
        nonlocal new
        new = prior.replace_one(new,a,b)
    sub("\t\tint best_metric = INT_MAX;\n\t\tfor (int i = 0; i < attempts; i++) {", """\t\tint best_metric = INT_MAX;
        const char *mode = std::getenv("P4_PACK_MODE");
        const bool hoist = mode && (std::strcmp(mode, "hoist") == 0 || std::strcmp(mode, "combined") == 0);
        const bool interior = mode && (std::strcmp(mode, "interior") == 0 || std::strcmp(mode, "combined") == 0);
        const int chartW = chartBitImage->width(), chartH = chartBitImage->height();
        const int widths[2] = {chartW,chartH}, heights[2] = {chartH,chartW};
        const int xr[2] = {maxResolution ? min(w+1,(int)maxResolution-chartW) : w+1,
                           maxResolution ? min(w+1,(int)maxResolution-chartH) : w+1};
        const int yr[2] = {maxResolution ? min(h+1,(int)maxResolution-chartH) : h+1,
                           maxResolution ? min(h+1,(int)maxResolution-chartW) : h+1};
        // Bound signed metric arithmetic for the fast path; otherwise use stock logic.
        const bool safeExtents = w >= 0 && h >= 0 && chartW >= 0 && chartH >= 0 &&
            w <= 16000 && h <= 16000 && chartW <= 16000 && chartH <= 16000;
\t\tfor (int i = 0; i < attempts; i++) {""")
    sub("""\t\t\tint cw = chartBitImage->width();
\t\t\tint ch = chartBitImage->height();
\t\t\tint r = options.rotateCharts ? m_rand.getRange(1) : 0;
\t\t\tif (r == 1)
\t\t\t\tswap(cw, ch);""","""\t\t\tint cw = chartBitImage->width();
\t\t\tint ch = chartBitImage->height();
\t\t\tint r = options.rotateCharts ? m_rand.getRange(1) : 0;
            if (hoist) { cw = widths[r]; ch = heights[r]; }
\t\t\telse if (r == 1)
\t\t\t\tswap(cw, ch);""")
    sub("""\t\t\tif (maxResolution > 0) {
\t\t\t\txRange = min(xRange, (int)maxResolution - cw);
\t\t\t\tyRange = min(yRange, (int)maxResolution - ch);
\t\t\t}""","""            if (hoist) { xRange = xr[r]; yRange = yr[r]; }
\t\t\telse if (maxResolution > 0) {
\t\t\t\txRange = min(xRange, (int)maxResolution - cw);
\t\t\t\tyRange = min(yRange, (int)maxResolution - ch);
\t\t\t}""")
    sub("\t\t\t// Early out.\n\t\t\tint area", """            // Every earlier successful in-bounds candidate would have terminated
            // the search already. A contained rectangle has the minimum metric.
            // Thus no metric comparison is needed for this case. Keep the same
            // RNG draws, collision call, first success, and placement ordering.
            if (interior && safeExtents && x >= 0 && y >= 0 && x <= w-cw && y <= h-ch) {
                if (atlasBitImage->canBlit(r == 1 ? *chartBitImageRotated : *chartBitImage, x, y)) {
                    *best_x=x; *best_y=y; *best_w=cw; *best_h=ch;
                    *best_r=options.rotateCharts ? r : 0;
                    return true;
                }
                continue;
            }
\t\t\t// Early out.
\t\t\tint area""")
    return text[:start]+new+text[end:]

def harness():
    text=prior.HARNESS
    text=prior.replace_one(text,"#include <chrono>","#include <chrono>\n#include <algorithm>\n#include <string>")
    text=prior.replace_one(text,"if (argc != 3) return 1;","if (argc != 5) return 1;\n    const std::string workload=argv[3], options=argv[4];\n    const bool mixed=workload==\"mixed\";")
    text=prior.replace_one(text,"    const auto t0 = Clock::now();", """    std::vector<uint32_t> inputVertices, inputIndices;
    uint64_t totalFaces=0;
    // Aggregate distribution measured from disconnected indexed components of
    // the accepted final GLB. This is a synthetic proxy, not pre-UV replay.
    const uint32_t freq[]={124560,29283,26613,20784,16600,12511,8293,3769,1016,161,52,23};
    const uint32_t lo[]={1,2,3,5,9,17,33,65,129,257,513,1025};
    const uint32_t hi[]={1,2,4,8,16,32,64,128,256,512,1024,7620};
    const auto t0 = Clock::now();""")
    start=text.index("        const uint32_t nx=2+(i%5)")
    end=text.index("        xa::MeshDecl m;",start)
    text=text[:start]+r'''        uint32_t nx=2+(i%5), ny=2+((i/5)%4);
        uint32_t desired=0;
        if (mixed) {
            uint32_t pick=(uint64_t(i)*104729u+12345u)%243665u;
            size_t b=0;
            while(b<11 && pick>=freq[b]) {pick-=freq[b]; ++b;}
            desired=lo[b]+((uint64_t(i)*7919u+17u)%(hi[b]-lo[b]+1));
            nx=std::max(2u,(uint32_t)std::sqrt(double(desired)/2.0)+1);
            ny=std::max(2u,(desired+2*(nx-1)-1)/(2*(nx-1))+1);
        }
        std::vector<float> v;
        std::vector<uint32_t> f;
        if (mixed && desired==1) {
            const float s=0.25f+float(i%23)*0.03f;
            v={0,0,0,s,0,0,0,s,0};
            f={0,1,2};
        } else {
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
        }
        inputVertices.push_back((uint32_t)v.size()/3);
        inputIndices.push_back((uint32_t)f.size());
        totalFaces+=f.size()/3;
'''+text[end:]
    text=prior.replace_one(text,"t=Clock::now(); xa::PackCharts(atlas); const double pack=elapsed(t);", """xa::PackOptions packOptions;
    if(options=="block") {packOptions.blockAlign=true; packOptions.padding=2; packOptions.resolution=2048;}
    if(options=="no-rotate") {packOptions.rotateCharts=false; packOptions.rotateChartsToAxis=false;}
    if(options=="fixed") {packOptions.resolution=2048; packOptions.texelsPerUnit=0.5f; packOptions.padding=1;}
    t=Clock::now(); xa::PackCharts(atlas,packOptions); const double pack=elapsed(t);""")
    text=prior.replace_one(text,"const uint32_t sourceVertices=(2+(i%5))*(2+((i/5)%4));\n        const uint32_t sourceIndices=6*(1+(i%5))*(1+((i/5)%4));","const uint32_t sourceVertices=inputVertices[i];\n        const uint32_t sourceIndices=inputIndices[i];")
    text=prior.replace_one(text,'<<",\\"charts\\":"<<atlas->chartCount<<"}"<<std::endl;', '<<",\\"charts\\":"<<atlas->chartCount<<",\\"faces\\":"<<totalFaces<<"}"<<std::endl;')
    return text

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--size",type=int,required=True)
    p.add_argument("--workload",choices=["grid","mixed"],required=True)
    p.add_argument("--options",choices=["default","block","no-rotate","fixed"],default="default")
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if args.size<1 or args.repeats<2 or not 2<=args.threads<=128 or "stock" not in args.modes:
        p.error("invalid benchmark arguments")
    src=args.source.resolve(); native=src/"third_party/xatlas"
    if prior.sha(native/"xatlas.cpp")!=SOURCE_SHA:
        raise RuntimeError("native upstream source hash mismatch")
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    rows=[]; failures=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        patched=tmp/"xatlas.cpp"; patched.write_text(patch_packing((native/"xatlas.cpp").read_text()))
        hp=tmp/"probe.cpp"; hp.write_text(harness())
        binaries={}
        for compiler in ("stock","tuned"):
            if compiler=="tuned" and not any("tuned" in x for x in args.modes): continue
            binary=tmp/compiler
            flags=[] if compiler=="stock" else ["-march=x86-64-v3","-mno-fma","-ffp-contract=off"]
            subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-pthread"]+flags+["-I",str(native),str(patched),str(hp),"-o",str(binary)],check=True)
            binaries[compiler]=binary
        for rep in range(args.repeats):
            for mode in (args.modes if rep%2==0 else list(reversed(args.modes))):
                label=f"{args.workload}-{args.size}-{args.options}-r{rep}-{mode}"
                op=tmp/"out.bin"; op.unlink(missing_ok=True)
                # Fix the already-tested scheduler mode across all packing runs.
                # Only the candidate placement implementation/compiler differs.
                env=dict(os.environ,P4_NATIVE_THREADS=str(args.threads),P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",
                         P4_PACK_MODE="combined" if mode.startswith("combined") else ("stock" if mode=="tuned" else mode))
                env.pop("P4_PROFILE",None)
                try:
                    cp=subprocess.run([str(binaries["tuned" if "tuned" in mode else "stock"]),str(args.size),
                                       str(op),args.workload,args.options],env=env,capture_output=True,text=True,timeout=300)
                    (out/(label+".log")).write_text(cp.stdout+"\n"+cp.stderr)
                    cp.check_returncode()
                    line=next(x for x in cp.stdout.splitlines() if x.startswith("P4_JSON "))
                    row=json.loads(line[8:]);row.update(mode=mode,repeat=rep,sha256=prior.sha(op))
                    rows.append(row);print("P4_PACK_ROW "+json.dumps(row),flush=True)
                except Exception as exc:
                    failures.append({"label":label,"error":str(exc)}); print("FAILED "+label+" "+str(exc),flush=True)
    stock={r["sha256"] for r in rows if r["mode"]=="stock"}
    summary={"workload":args.workload,"options":args.options,"size":args.size,"threads":args.threads,
             "cpu_count":os.cpu_count(),"modes":{}}
    for mode in args.modes:
        group=[r for r in rows if r["mode"]==mode]
        equal=len(stock)==1 and len(group)==args.repeats and {r["sha256"] for r in group}==stock
        summary["modes"][mode]={"exact":equal,"runs":len(group),
            **{k:statistics.median(r[k] for r in group) for k in ("submission_s","compute_s","pack_s") if group}}
        if not equal: failures.append({"mode":mode,"error":"Output differs from reference or runs missing"})
    print("P4_PACK_SUMMARY "+json.dumps(summary),flush=True)
    (out/"results.json").write_text(json.dumps({"summary":summary,"rows":rows,"failures":failures},indent=2))
    return int(bool(failures))
if __name__=="__main__":
    raise SystemExit(main())
