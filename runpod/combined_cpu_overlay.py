"""Apply only verified CPU-tested candidates to the accepted #133 runtime."""
import os
from pathlib import Path
import sys
import hashlib
import importlib.metadata
import subprocess
import shutil
import tempfile
import json

BASE="338b7aa74feaffba5749742631d0cf5bb5a4537a"
UPSTREAM="12289e1062f0603f2f0d0771b02e1395d247f26f"
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"tools"))
sys.path.insert(0,"/app")
from inference_runtime_patch import PATCHES
from memory_only import patched_decoder,patched_performance_sampler
import uv_native_cpu_probe as prior
import uv_packing_cpu_probe as packing
import uv_combined_cpu_probe as combined

def verify_and_patch():
    if os.environ.get("SPATIALA_REVISION")!=BASE:
        raise RuntimeError("incorrect inherited worker revision")
    root=Path("/opt/TRELLIS.2/trellis2")
    stock=HERE/"trellis2"
    planned={}
    for rel,fn in PATCHES.items():
        raw=(stock/rel).read_text()
        if rel.endswith("sparse_unet_vae.py"): raw=patched_decoder(raw)
        if rel.endswith("flow_euler.py"): raw=patched_performance_sampler(raw)
        path=root/rel
        current=path.read_text()
        if current!=raw:
            raise RuntimeError("inherited runtime source mismatch: "+rel)
        new=fn(current);compile(new,str(path),"exec");planned[path]=new
    for path,new in planned.items():path.write_text(new)
    for f in ("inference_cpu_candidates.py","export_storage_cpu_candidates.py"):
        shutil.copyfile(HERE/"tools"/f,Path("/app")/f)
    # Preserve all original copy integrity checks and hydration behavior when disabled.
    p=Path("/app/global_weights.py")
    s=p.read_text()
    anchor="def copy_checked(src, dst, expected=None):\n"
    if s.count(anchor)!=1:raise RuntimeError("unexpected hydration source")
    s=s.replace(anchor,anchor+"""    if os.getenv("SPATIALA_HYDRATE_REUSE_BUFFER") == "1":
        from export_storage_cpu_candidates import copy_checked_reuse
        return copy_checked_reuse(src, dst, expected)
""",1)
    compile(s,str(p),"exec");p.write_text(s)
    # Lightweight logging: one summary per sampling scope, no GPU sync.
    p=Path("/app/inference_cpu_candidates.py");s=p.read_text()
    anchor='        scope["entries"].clear()\n'
    if s.count(anchor)!=1:raise RuntimeError("unexpected cache scope")
    s=s.replace(anchor,'''        import logging
        logging.getLogger(__name__).info("Cross KV cache: hits=%d misses=%d accounted_bytes=%d limit=%d",
            scope["hits"],scope["misses"],scope["bytes"],scope["limit"])
'''+anchor,1)
    compile(s,str(p),"exec");p.write_text(s)
    # Record the experimental flags in the established performance report.
    p=Path("/app/queue_handler.py");s=p.read_text()
    anchor='"SPATIALA_GLOBAL_HYDRATE_WORKERS", "SPATIALA_WEIGHT_LOAD_THREADS")'
    if s.count(anchor)!=1:raise RuntimeError("unexpected timing source")
    s=s.replace(anchor,anchor[:-1]+', "SPATIALA_C2S_INDEX_REUSE", "SPATIALA_SPARSE_BATCH_BROADCAST", "SPATIALA_CROSS_KV_CACHE", "SPATIALA_CROSS_KV_CACHE_MIB", "SPATIALA_FINAL_EULER_ONLY", "SPATIALA_HYDRATE_REUSE_BUFFER", "P4_WAKE_ONE", "P4_SAFE_QUEUE", "P4_SCHED_POLICY", "P4_PACK_MODE")',1)
    compile(s,str(p),"exec");p.write_text(s)
    print("Verified inherited inference source and applied opt-in candidates",flush=True)

def binding_smoke(package, binary):
    # Deliberately avoid importing CuMesh CUDA modules in the CPU-only build.
    import types
    import importlib.util
    import torch
    import time
    torch.set_num_threads(4)
    pkg=types.ModuleType("cumesh");pkg.__path__=[str(package)]
    sys.modules["cumesh"]=pkg
    name="cumesh._cumesh_xatlas"
    spec=importlib.util.spec_from_file_location(name,str(binary))
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    pkg._cumesh_xatlas=mod
    from cumesh.xatlas import Atlas
    hashes=[]
    for n in (64,8192):
        a=Atlas()
        templates=[]
        for i in range(97):
            if i%3==0:
                v=torch.tensor([[0.,0.,0.],[1.+i*.01,0.,0.],[0.,.5+i*.02,0.]],dtype=torch.float32)
                f=torch.tensor([[0,1,2]],dtype=torch.int32)
            else:
                nx=2+i%5;ny=2+(i//5)%4
                v=torch.tensor([[x*(.4+.01*i),y*(.6+.003*i),((x*7+y*11+i)%9)*.006] for y in range(ny) for x in range(nx)],dtype=torch.float32)
                f=torch.tensor([[b,b+1,b+nx] if k==0 else [b+1,b+nx+1,b+nx] for y in range(ny-1) for x in range(nx-1) for b in [y*nx+x] for k in range(2)],dtype=torch.int32)
            templates.append((v,f))
        for i in range(n):a.add_mesh(*templates[i%len(templates)])
        a.compute_charts(verbose=False);a.pack_charts(verbose=False)
        h=hashlib.sha256()
        for i in range(n):
            vm,faces,uv=a.get_mesh(i)
            assert len(faces)==len(templates[i%len(templates)][1])
            assert torch.isfinite(uv).all()
            for t in (vm,faces,uv):
                h.update(str((tuple(t.shape),t.dtype,t.stride())).encode())
                h.update(t.contiguous().numpy().tobytes())
        hashes.append(h.hexdigest())
    print("P4_WORKER_BINDING "+json.dumps(hashes),flush=True)

def build_native():
    import torch
    from torch.utils.cpp_extension import load
    dist=importlib.metadata.distribution("cumesh")
    package=Path(dist.locate_file("cumesh"))
    matches=list(package.glob("_cumesh_xatlas*.so"))
    if len(matches)!=1:raise RuntimeError("unexpected installed xatlas binary")
    original=matches[0]
    for path,expected in prior.REFERENCE_HASHES.items():
        actual=package/Path(path).name
        if prior.sha(actual)!=expected:raise RuntimeError("installed CuMesh wrapper mismatch: "+path)
    # Use only the pinned xatlas source and original binding; leave all CUDA
    # extensions untouched. The new extension is compiled against worker torch.
    native=HERE/"CuMesh"/"third_party/xatlas"
    if prior.sha(native/"xatlas.cpp")!=packing.SOURCE_SHA:raise RuntimeError("unexpected upstream source")
    raw=(native/"xatlas.cpp").read_text()
    build=HERE/"xatlas-build";build.mkdir()
    cpp=build/"xatlas.cpp";cpp.write_text(combined.notify(combined.combined(raw)))
    os.environ["MAX_JOBS"]="1"
    mod=load(name="_cumesh_xatlas",sources=[str(cpp),str(native/"binding.cpp")],
             extra_include_paths=[str(native)],extra_cflags=["-O3","-std=c++17","-DNDEBUG"],
             build_directory=str(build),with_cuda=False,verbose=True)
    candidate=Path(mod.__file__)
    env=dict(os.environ,P4_WAKE_ONE="1",P4_SAFE_QUEUE="1",P4_SCHED_POLICY="top",P4_PACK_MODE="combined")
    env.pop("P4_NATIVE_THREADS",None)
    reports=[]
    for mode,binary in (("installed",original),("candidate",candidate)):
        cp=subprocess.run([sys.executable,__file__,"--smoke",str(package),str(binary)],env=env,
                          capture_output=True,text=True,timeout=240)
        print(cp.stdout,flush=True);print(cp.stderr,flush=True);cp.check_returncode()
        reports.append(json.loads(next(l[len("P4_WORKER_BINDING "):] for l in cp.stdout.splitlines() if l.startswith("P4_WORKER_BINDING "))))
    if reports[0]!=reports[1]:raise RuntimeError("worker xatlas output mismatch")
    print("Verified original installed and candidate xatlas output equivalence; torch="+torch.__version__,flush=True)
    # Keep the original binary for provenance; rollback remains the accepted image.
    backup=Path("/app/xatlas-stock");backup.mkdir(exist_ok=True)
    shutil.copy2(original,backup/original.name)
    shutil.copy2(candidate,original)
    print("Installed optimized xatlas: "+str(original),flush=True)

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--smoke":
        binding_smoke(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        verify_and_patch();build_native()
