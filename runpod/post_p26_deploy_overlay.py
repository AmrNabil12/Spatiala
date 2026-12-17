"""P27-P39 deployment on immutable, visually qualified P26 image.
Native rebuilds use only pinned sources; all old paths remain available."""
import os,sys,shutil,subprocess,hashlib,json,importlib.metadata
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"tools"))
sys.path.insert(0,"/app")
from memory_only import patched_decoder,verify_native_contract
from inference_runtime_patch import patch_decoder,patch_spatial,patch_attention
from terminal_coords_cpu_candidate import patch as terminal_patch
from residual_cpu_candidate import patch as residual_patch
from attention_storage_cpu_candidate import patch_attention as repack_patch
from norm_storage_candidate import patch as rms_patch
from compact_gather_candidate import patch as gather_patch
from rope_private_candidate import patch as rope_patch
from decoder_activation_candidate import patch as activation_patch
from decoder_norm_chunk_candidate import patch as norm_patch
from normalized_kv_candidate import patch as kv_patch
from fused_pointwise_candidate import patch as fused_patch
from texture_export_candidate import patch as texture_patch
from hydration_watchdog_candidate import patch as watchdog_patch
from verified_blob_receipt import patch_hydration
from uv_frontier_cpu_probe import patch as frontier_patch
from simplify_scan_candidate import patch as simplify_patch
from flex_neighbor_specialization_probe import patch as neighbor_patch
from flex_loop_hoist_cpu_probe import patch as loop_patch
from flex_gemm_workspace import apply as workspace_patch
import uv_final_overlay as uv
BASE="57a3d6f5cd634304fc06a201e2cee0823338ebc6"
FLAGS=("SPATIALA_RMS_PRIVATE_BUFFER","SPATIALA_C2S_COMPACT_GATHER",
       "SPATIALA_SIMPLIFY_COMPACTION","SPATIALA_RASTER_REUSE_BUFFER",
       "SPATIALA_BAKE_SINGLE_TRANSFER","SPATIALA_HYDRATE_WATCHDOG",
       "P32_BOUNDARY_FRONTIER","SPATIALA_FUSED_TRANSFORMER_POINTWISE",
       "SPATIALA_FLEX_LOOP_HOIST","SPATIALA_ROPE_PRIVATE_BUFFER",
       "SPATIALA_DECODER_PRIVATE_SILU","SPATIALA_DECODER_CHUNKED_NORM",
       "SPATIALA_FLEX_NEIGHBOR_SPECIALIZE","SPATIALA_NORMALIZED_KV_CACHE")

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

def guarded_loop(raw):
    check(raw,"18a8b2c594c16854d3ac482671aff674634cf93e7985afbdc2ede529775f81da")
    cand=loop_patch(raw)
    start=raw.index("@triton_autotune(")
    stop=raw.index("\n\ndef sparse_submanifold_conv_fwd_masked_implicit_gemm(",start)
    a=cand.index("@triton_autotune(");b=cand.index("\n\ndef sparse_submanifold_conv_fwd_masked_implicit_gemm(",a)
    # Same function/cache names and existing autotune key. Select only at
    # module import, so the worker must restart after changing the flag.
    indent=lambda s:"".join("    "+l if l.strip() else l for l in s.splitlines(keepends=True))
    return raw[:start]+"import os\nif os.getenv('SPATIALA_FLEX_LOOP_HOIST')=='1':\n"+indent(cand[a:b])+"\nelse:\n"+indent(raw[start:stop])+"\n"+raw[stop:]

def patch_python():
    if os.environ.get("SPATIALA_REVISION")!=BASE:raise RuntimeError("wrong inherited worker revision")
    root=Path("/opt/TRELLIS.2/trellis2");app=Path("/app");src=HERE/"source"
    plan={}
    cases=(
       ("models/sc_vaes/sparse_unet_vae.py",(patched_decoder,patch_decoder,terminal_patch,residual_patch),(activation_patch,norm_patch)),
       ("modules/sparse/spatial/spatial2channel.py",(patch_spatial,),(gather_patch,)),
       ("modules/sparse/attention/modules.py",(patch_attention,repack_patch),(rms_patch,kv_patch)),
       ("modules/sparse/attention/rope.py",(),(rope_patch,)),
       ("modules/sparse/transformer/modulated.py",(),(fused_patch,)))
    for rel,before,after in cases:
        p=root/rel
        expected=(src/Path(rel).name).read_text()
        for f in before:expected=f(expected)
        if p.read_text()!=expected:raise RuntimeError("inherited source mismatch "+rel)
        s=expected
        for f in after:s=f(s)
        plan[p]=s
    p=app/"global_weights.py"
    expected=(src/"global_weights.py").read_text()
    anchor="def copy_checked(src, dst, expected=None):\n"
    expected=one(expected,anchor,anchor+'''    if os.getenv("SPATIALA_HYDRATE_REUSE_BUFFER") == "1":
        from export_storage_cpu_candidates import copy_checked_reuse
        return copy_checked_reuse(src, dst, expected)
''')
    expected=patch_hydration(expected)
    if p.read_text()!=expected:raise RuntimeError("inherited hydration source mismatch")
    plan[p]=watchdog_patch(expected)
    p=Path(importlib.metadata.distribution("o-voxel").locate_file("o_voxel/postprocess.py"))
    raw=p.read_text()
    if "extend_uv_padding(mask, base_color, metallic, roughness, alpha)" not in raw:raise RuntimeError("custom padding missing")
    plan[p]=texture_patch(raw)
    if "extend_uv_padding(mask, base_color, metallic, roughness, alpha)" not in plan[p]:raise RuntimeError("custom padding changed")
    verify_native_contract()
    flex=Path(importlib.metadata.distribution("flex_gemm").locate_file("flex_gemm"))
    p=flex/"kernels/triton/spconv/sparse_submanifold_conv_fwd_masked_implicit_gemm.py"
    plan[p]=guarded_loop(p.read_text())
    p=app/"queue_handler.py"
    anchor='"SPATIALA_KV_UNIQUE_STORAGE")'
    plan[p]=one(p.read_text(),anchor,anchor[:-1]+", "+", ".join(json.dumps(f) for f in FLAGS)+")")
    for p,s in plan.items():compile(s,str(p),"exec")
    for p,s in plan.items():p.write_text(s)
    for f in ("norm_storage_candidate.py","compact_gather_candidate.py","rope_private_candidate.py",
              "decoder_activation_candidate.py","decoder_norm_chunk_candidate.py","normalized_kv_candidate.py",
              "fused_pointwise_candidate.py","texture_export_candidate.py","hydration_watchdog_candidate.py"):
        shutil.copy2(HERE/"tools"/f,app/f)
    start=app/"start.sh"
    raw=start.read_text()
    anchor="python -c 'import torch; from gpu_policy import validate_cuda; print(validate_cuda(torch))'"
    raw=one(raw,anchor,anchor+"\npython -c 'import torch; assert torch.cuda.get_device_capability(0)==(8,9), \"P27-P39 experimental image requires Ada SM89\"'")
    start.write_text(raw)
    print("P27-P39 inherited Python and texture padding verified",flush=True)

def build_xatlas():
    # Reuse the proven binding smoke harness; patch function is the P32
    # native source transformation, preserving P21 and P4 code.
    uv.HERE=HERE
    uv.runtime_patch=frontier_patch
    os.environ["P32_BOUNDARY_FRONTIER"]="1"
    uv.build_native()
    os.environ.pop("P32_BOUNDARY_FRONTIER",None)

def build_native():
    # Only main CUDA extensions; retain installed package wrappers, cubvh,
    # xatlas, autotune files and the already qualified backward-memory fix.
    cu=HERE/"CuMesh";fg=HERE/"FlexGEMM"
    p=cu/"src/simplify.cu";p.write_text(guarded_simplify(p.read_text()))
    p=fg/"flex_gemm/kernels/cuda/spconv/subm_neighbor_map.cu";p.write_text(guarded_neighbor(p.read_text()))
    workspace_patch(fg/"flex_gemm/kernels/cuda/spconv/migemm_neighmap_pp.cu")
    p=cu/"setup.py";p.write_text(one(p.read_text(),"    ext_modules=ext_modules,","    ext_modules=ext_modules[:1],"))
    # Build against the exact installed torch ABI, Ada only for this endpoint.
    env=dict(os.environ,MAX_JOBS="2",TORCH_CUDA_ARCH_LIST="8.9",BUILD_TARGET="cuda")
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
        if "sm_89" not in info:raise RuntimeError("missing Ada cubin")
        backup=Path("/app/post-p26-native")/pkg;backup.mkdir(parents=True,exist_ok=True)
        shutil.copy2(old[0],backup/old[0].name)
        shutil.copy2(new[0],old[0])
        print("P29/P38 native extension compiled and installed: "+str(old[0]),flush=True)

if __name__=="__main__":
    patch_python()
    build_xatlas()
    build_native()
