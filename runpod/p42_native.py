"""Recompile only P29/P38 native extensions for the three 24GB GPU architectures.
Reuse the already validated source transformations and preserve every other P41 component."""
import os,sys,shutil,subprocess,hashlib,importlib.metadata
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,"/app")
from simplify_scan_candidate import patch as simplify_patch
from flex_neighbor_specialization_probe import patch as neighbor_patch
from flex_gemm_workspace import apply as workspace_patch
def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()
def one(s,a,b):
    if s.count(a)!=1:raise RuntimeError("unexpected source anchor "+a[:100])
    return s.replace(a,b,1)
def check(s,want):
    if sha(s)!=want:raise RuntimeError("unexpected pinned native source SHA "+sha(s))
def write(p,s):
    compile(s,str(p),"exec");p.write_text(s)
def guarded_simplify(raw):
    check(raw,"393323e1168a6be5cbaf332c85a4d1be18cfda88f463cc33a0a8e5c6ef03df07")
    new=simplify_patch(raw)
    # Both function versions reside in one extension, with the original code
    # intact and a host-side flag. No change to collapse decisions.
    name="void collapse_edges("
    end="\n\n\nstd::tuple<int, int> CuMesh::simplify_step"
    a=raw.index(name);b=raw.index(end,a)
    c=new.index(name);d=new.index(end,c)
    original=raw[a:b].replace(name,"static void p29_stock_collapse_edges(",1)
    candidate=new[c:d].replace(name,"static void p29_candidate_collapse_edges(",1)
    dispatch='''
void collapse_edges(CuMesh& ctx,float collapse_thresh,cudaStream_t stream) {
    const char* enabled=std::getenv("SPATIALA_SIMPLIFY_COMPACTION");
    if (enabled && enabled[0]=='1' && enabled[1]=='\\0')
        p29_candidate_collapse_edges(ctx,collapse_thresh,stream);
    else
        p29_stock_collapse_edges(ctx,collapse_thresh,stream);
}
'''
    return "#include <cstdlib>\n"+new[:c]+original+"\n"+candidate+"\n"+dispatch+new[d:]

def guarded_neighbor(raw):
    check(raw,"7e6ffd2e476ec2144d53388e48c862640ff6bb2e882ad6f6380d6825fd18649c")
    s=neighbor_patch(raw)
    anchor="if (Kw==3 && Kh==3 && Kd==3 && Dw==1 && Dh==1 && Dd==1)"
    if s.count(anchor)!=2:raise RuntimeError("unexpected specialization")
    return "#include <cstdlib>\n"+s.replace(anchor,
        'if (std::getenv("SPATIALA_FLEX_NEIGHBOR_SPECIALIZE") && std::getenv("SPATIALA_FLEX_NEIGHBOR_SPECIALIZE")[0]==\'1\' && Kw==3 && Kh==3 && Kd==3 && Dw==1 && Dh==1 && Dd==1)')

def build_native():
    # Only main CUDA extensions; retain installed package wrappers, cubvh,
    # xatlas, autotune files and the already qualified backward-memory fix.
    cu=HERE/"CuMesh";fg=HERE/"FlexGEMM"
    p=cu/"src/simplify.cu";p.write_text(guarded_simplify(p.read_text()))
    p=fg/"flex_gemm/kernels/cuda/spconv/subm_neighbor_map.cu";p.write_text(guarded_neighbor(p.read_text()))
    workspace_patch(fg/"flex_gemm/kernels/cuda/spconv/migemm_neighmap_pp.cu")
    p=cu/"setup.py";p.write_text(one(p.read_text(),"    ext_modules=ext_modules,","    ext_modules=ext_modules[:1],"))
    # Build against the exact installed torch ABI, Ada only for this endpoint.
    env=dict(os.environ,MAX_JOBS="2",TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0",BUILD_TARGET="cuda")
    for project,pkg,pattern,dist in ((cu,"cumesh","_C*.so","cumesh"),(fg,"flex_gemm/kernels","cuda*.so","flex_gemm")):
        # setup.py may merge packaged autotune defaults into HOME. Keep
        # inherited cache contents untouched while compiling native extensions.
        build_home=HERE/"build-home";build_home.mkdir(exist_ok=True)
        subprocess.run([sys.executable,"setup.py","build_ext","--inplace"],
                       cwd=project,env=dict(env,HOME=str(build_home)),check=True)
        new=list((project/pkg).glob(pattern))
        destdir=Path(importlib.metadata.distribution(dist).locate_file(pkg))
        old=list(destdir.glob(pattern))
        if len(new)!=1 or len(old)!=1:raise RuntimeError("unexpected extension outputs "+str((new,old)))
        info=subprocess.check_output(["cuobjdump","--list-elf",str(new[0])],text=True)
        if any(x not in info for x in ("sm_86","sm_89","sm_120")):raise RuntimeError("missing P42 GPU cubin")
        backup=Path("/app/p42-native-ada-backup")/pkg;backup.mkdir(parents=True,exist_ok=True)
        shutil.copy2(old[0],backup/old[0].name)
        shutil.copy2(new[0],old[0])
        print("P29/P38 native extension compiled and installed: "+str(old[0]),flush=True)


if __name__=="__main__":build_native()
