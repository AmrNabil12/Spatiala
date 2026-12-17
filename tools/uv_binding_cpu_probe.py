"""P4 Python binding ABI test; stock/candidate in separate CPU processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types

import uv_native_cpu_probe as prior
import uv_packing_cpu_probe as packing
import uv_combined_cpu_probe as combined

def child(source, build, mode, sizes):
    import torch
    from torch.utils.cpp_extension import load
    native=source/"third_party/xatlas"
    if prior.sha(native/"xatlas.cpp")!=packing.SOURCE_SHA:
        raise RuntimeError("unexpected native source")
    for path,expected in prior.REFERENCE_HASHES.items():
        if prior.sha(source/path)!=expected:raise RuntimeError("wrapper source mismatch")
    raw=(native/"xatlas.cpp").read_text()
    cpp=build/"xatlas.cpp"
    cpp.write_text(combined.baseline(raw) if mode=="stock" else combined.notify(combined.combined(raw)))
    os.environ["MAX_JOBS"]="1"
    os.environ.update(P4_NATIVE_THREADS="4",P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",
                      P4_SCHED_POLICY="top",P4_PACK_MODE="combined")
    # Use the original native binding, same exported module name and PyTorch ABI.
    module=load(name="_cumesh_xatlas",sources=[str(cpp),str(native/"binding.cpp")],
                extra_include_paths=[str(native)],extra_cflags=["-O3","-DNDEBUG"],
                build_directory=str(build),with_cuda=False,verbose=True)
    pkg=types.ModuleType("cumesh");pkg.__path__=[str(source/"cumesh")]
    sys.modules["cumesh"]=pkg
    sys.modules["cumesh._cumesh_xatlas"]=module
    pkg._cumesh_xatlas=module
    from cumesh.xatlas import Atlas
    torch.set_num_threads(4)
    report={"torch":torch.__version__,"cxx11_abi":bool(torch.compiled_with_cxx11_abi()),"python":sys.version.split()[0],"mode":mode}
    rows=[]
    for n in sizes:
        atlas=Atlas()
        # Deterministic mixed templates with small/large triangles, not replay.
        templates=[]
        for i in range(97):
            if i%3==0:
                f=torch.tensor([[0,1,2]],dtype=torch.int32)
                v=torch.tensor([[0.,0.,0.],[1.+i*.01,0.,0.],[0.,.5+i*.02,0.]],dtype=torch.float32)
            else:
                nx=2+i%5;ny=2+(i//5)%4
                v=torch.tensor([[x*(.4+.01*i),y*(.6+.003*i),((x*7+y*11+i)%9)*.006] for y in range(ny) for x in range(nx)],dtype=torch.float32)
                f=torch.tensor([[a,a+1,a+nx] if k==0 else [a+1,a+nx+1,a+nx] for y in range(ny-1) for x in range(nx-1) for a in [y*nx+x] for k in range(2)],dtype=torch.int32)
            templates.append((v,f))
        start=time.perf_counter()
        for i in range(n):atlas.add_mesh(*templates[i%len(templates)])
        sub=time.perf_counter()-start
        start=time.perf_counter();atlas.compute_charts(verbose=n<100);comp=time.perf_counter()-start
        start=time.perf_counter();atlas.pack_charts(verbose=n<100);pack=time.perf_counter()-start
        start=time.perf_counter();h=hashlib.sha256();total_faces=0
        for i in range(n):
            vm,faces,uv=atlas.get_mesh(i)
            v,f=templates[i%len(templates)]
            assert len(faces)==len(f) and vm.dtype==faces.dtype==torch.int32 and uv.dtype==torch.float32
            assert torch.isfinite(uv).all() and (vm>=0).all() and (vm<len(v)).all()
            total_faces+=len(faces)
            for t in (vm,faces,uv):
                h.update(str((tuple(t.shape),t.dtype,t.stride())).encode());h.update(t.contiguous().numpy().tobytes())
        rows.append({"meshes":n,"faces":total_faces,"submission_s":sub,"compute_s":comp,"pack_s":pack,
                     "gather_s":time.perf_counter()-start,"sha256":h.hexdigest()})
        print("P4_BIND_ROW "+json.dumps(rows[-1]),flush=True)
    print("P4_BIND "+json.dumps(dict(report,rows=rows)),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--child",choices=["stock","candidate"])
    p.add_argument("--build",type=Path)
    p.add_argument("--sizes",nargs="+",type=int,default=[64,8192,109829])
    a=p.parse_args()
    if a.child:return child(a.source,a.build,a.child,a.sizes)
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);results={}
        for mode in ("stock","candidate"):
            build=d/mode;build.mkdir()
            cp=subprocess.run([sys.executable,__file__,"--source",str(a.source),"--child",mode,"--build",str(build),
                               "--sizes",*map(str,a.sizes)],capture_output=True,text=True,timeout=600)
            print(cp.stdout,flush=True);print(cp.stderr,flush=True);cp.check_returncode()
            results[mode]=json.loads(next(l[len("P4_BIND "):] for l in cp.stdout.splitlines() if l.startswith("P4_BIND ")))
        a,b=results["stock"],results["candidate"]
        assert a["torch"]==b["torch"] and a["cxx11_abi"]==b["cxx11_abi"]
        for x,y in zip(a["rows"],b["rows"]):
            assert x["meshes"]==y["meshes"] and x["faces"]==y["faces"] and x["sha256"]==y["sha256"],(x,y)
        print("P4_BIND_SUMMARY "+json.dumps({"exact":True,"stock":a,"candidate":b}),flush=True)
if __name__=="__main__":main()
