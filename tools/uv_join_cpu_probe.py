"""Separate xatlas join, parameterization, and progress overhead on CPU.
Build the accepted candidate once, run independent processes with exact output checks.
The extra join binding is test-only; this never changes an installed worker.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import types
import uv_native_cpu_probe as prior
import uv_packing_cpu_probe as packing
import uv_combined_cpu_probe as combined

MODES=("accepted","joined","quiet","quiet-all")
def build(source,root):
    from torch.utils.cpp_extension import load
    native=source/"third_party/xatlas"
    if prior.sha(native/"xatlas.cpp")!=packing.SOURCE_SHA:raise RuntimeError("unexpected source")
    cpp=root/"xatlas.cpp";cpp.write_text(combined.notify(combined.combined((native/"xatlas.cpp").read_text())))
    b=(native/"binding.cpp").read_text()
    b=prior.replace_one(b,"    void ComputeCharts(cumesh_xatlas::ChartOptions options,",
        """    void JoinForProbe() {
        py::gil_scoped_release gil;
        cumesh_xatlas::AddMeshJoin(m_atlas);
    }

    void ComputeCharts(cumesh_xatlas::ChartOptions options,""")
    b=prior.replace_one(b,'.def("add_mesh", &cumesh_xatlas::XAtlasWrapper::AddMesh)', '.def("add_mesh", &cumesh_xatlas::XAtlasWrapper::AddMesh)\n        .def("join_for_probe", &cumesh_xatlas::XAtlasWrapper::JoinForProbe)')
    binding=root/"binding.cpp";binding.write_text(b)
    os.environ["MAX_JOBS"]="1"
    m=load(name="_cumesh_xatlas",sources=[str(cpp),str(binding)],extra_include_paths=[str(native)],
        extra_cflags=["-O3","-DNDEBUG"],build_directory=str(root),with_cuda=False,verbose=True)
    return Path(m.__file__)

def child(source,binary,n,mode):
    import torch
    import importlib.util
    import contextlib
    import io
    torch.set_num_threads(4)
    pkg=types.ModuleType("cumesh");pkg.__path__=[str(source/"cumesh")];sys.modules["cumesh"]=pkg
    name="cumesh._cumesh_xatlas"
    spec=importlib.util.spec_from_file_location(name,str(binary));m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);pkg._cumesh_xatlas=m
    from cumesh.xatlas import Atlas
    from tqdm import tqdm
    templates=[]
    for i in range(257):
        if i%2==0:
            v=torch.tensor([[0.,0.,0.],[1.+i*.01,0.,0.],[0.,.5+i*.02,0.]],dtype=torch.float32)
            f=torch.tensor([[0,1,2]],dtype=torch.int32)
        else:
            nx=2+i%9;ny=2+(i//5)%7
            v=torch.tensor([[x*(.4+.01*i),y*(.6+.003*i),((x*7+y*11+i)%9)*.006] for y in range(ny) for x in range(nx)],dtype=torch.float32)
            f=torch.tensor([[b,b+1,b+nx] if k==0 else [b+1,b+nx+1,b+nx] for y in range(ny-1) for x in range(nx-1) for b in [y*nx+x] for k in range(2)],dtype=torch.int32)
        templates.append((v,f))
    a=Atlas()
    calls=[0];callback_time=[0.]
    make=a._create_progress_callback
    def counted():
        callback=make()
        def invoke(*args):
            t=time.perf_counter()
            try:return callback(*args)
            finally:
                calls[0]+=1;callback_time[0]+=time.perf_counter()-t
        return invoke
    a._create_progress_callback=counted
    t=time.perf_counter()
    for i in range(n):a.add_mesh(*templates[i%len(templates)])
    add=time.perf_counter()-t
    t=time.perf_counter()
    if mode!="accepted":a.atlas.join_for_probe()
    join=time.perf_counter()-t
    verbose=mode in ("accepted","joined")
    with contextlib.redirect_stderr(io.StringIO()):
        t=time.perf_counter();a.compute_charts(verbose=verbose);chart=time.perf_counter()-t
        t=time.perf_counter();a.pack_charts(verbose=verbose);pack=time.perf_counter()-t
    h=hashlib.sha256()
    for i in range(n):
        vm,f,uv=a.get_mesh(i)
        assert len(f)==len(templates[i%len(templates)][1]) and torch.isfinite(uv).all()
        for x in (vm,f,uv):
            h.update(str((tuple(x.shape),x.dtype,x.stride())).encode());h.update(x.contiguous().numpy().tobytes())
    print("P12_CHART "+json.dumps({"mode":mode,"meshes":n,"add_s":add,"join_s":join,"chart_s":chart,
          "pack_s":pack,"total_s":add+join+chart+pack,"callback_calls":calls[0],"callback_s":callback_time[0],
          "sha256":h.hexdigest()}),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--meshes",type=int,default=109829)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--mode",choices=MODES)
    p.add_argument("--binary",type=Path)
    a=p.parse_args()
    if a.mode:return child(a.source,a.binary,a.meshes,a.mode)
    with tempfile.TemporaryDirectory() as d:
        binary=build(a.source,Path(d));rows=[]
        for rep in range(a.repeats):
            for mode in MODES if rep%2==0 else MODES[::-1]:
                env=dict(os.environ,P4_NATIVE_THREADS=str(a.threads),P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",
                    P4_SCHED_POLICY="all" if mode=="quiet-all" else "top",P4_PACK_MODE="combined")
                cp=subprocess.run([sys.executable,__file__,"--source",str(a.source),"--binary",str(binary),
                    "--mode",mode,"--meshes",str(a.meshes)],env=env,capture_output=True,text=True,timeout=300)
                print(cp.stdout,flush=True);print(cp.stderr,flush=True);cp.check_returncode()
                rows.append(json.loads(next(l[len("P12_CHART "):] for l in cp.stdout.splitlines() if l.startswith("P12_CHART "))))
    exact=len({r["sha256"] for r in rows})==1
    summary={mode:{k:statistics.median(r[k] for r in rows if r["mode"]==mode)
        for k in ("add_s","join_s","chart_s","pack_s","total_s","callback_calls","callback_s")} for mode in MODES}
    print("P12_SUMMARY "+json.dumps({"threads":a.threads,"meshes":a.meshes,"exact":exact,"results":summary}),flush=True)
    if not exact:raise RuntimeError("output mismatch")
if __name__=="__main__":main()
