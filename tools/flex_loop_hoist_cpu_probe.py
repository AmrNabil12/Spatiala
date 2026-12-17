"""P34: hoist neighbor metadata in the original FlexGEMM masked forward kernel.
Exact tile/reduction traversal CPU oracle; offline SM89 compilation, no GPU execution."""
import argparse, hashlib, importlib.util,json,re,sys,tempfile
from pathlib import Path
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

def patch(src):
    a=src.index("    for k in range(num_k * valid_kernel_seglen):")
    b=src.index("    c = accumulator.to(input.type.element_ty)",a)
    old=src[a:b]
    start="        input_ptr = input +"
    idx=old.index(start)
    rest=old[idx:]
    assert rest.count("        neigh_mask = neighbor_offset_n != 0xffffffff\n")==1
    rest=rest.replace("        neigh_mask = neighbor_offset_n != 0xffffffff\n","")
    new="""    for v_index in range(valid_kernel_seglen):
        v = tl.load(valid_kernel + valid_kernel_start + v_index)
        neighbor_offset_n = tl.load(neighbor + offset_sorted_n * V + v)
        neigh_mask = neighbor_offset_n != 0xffffffff
        for bk in range(num_k):
"""+''.join("    "+line if line.strip() else line for line in rest.splitlines(keepends=True))
    return src[:a]+new+src[b:]

def oracle():
    cases=0
    for ci in (16,32,64,128,256,512,1024,1536):
        for bk in (16,32,64,128):
            for count in (0,1,3,13,27):
                num=(ci+bk-1)//bk
                assert [(k//num,k%num) for k in range(num*count)]==[(v,k) for v in range(count) for k in range(num)]
                cases+=1
    return cases

def load_kernel(source,name,d):
    # Only strip decorators that choose launch configs, not the kernel body.
    start=source.index("@triton.jit\ndef sparse_submanifold_conv_fwd_masked_implicit_gemm_kernel(")
    end=source.index("\n\ndef sparse_submanifold_conv_fwd_masked_implicit_gemm(",start)
    raw="import triton\nimport triton.language as tl\n"+source[start:end]+"\n"
    p=d/(name+".py");p.write_text(raw)
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m.sparse_submanifold_conv_fwd_masked_implicit_gemm_kernel

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);a=p.parse_args()
    path=a.source/"flex_gemm/kernels/triton/spconv/sparse_submanifold_conv_fwd_masked_implicit_gemm.py"
    raw=path.read_text();cand=patch(raw)
    print("P34_ORDER "+json.dumps({"cases":oracle(),"source_sha256":hashlib.sha256(raw.encode()).hexdigest(),"exact":True}),flush=True)
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        ks={m:load_kernel(s,m,d) for m,s in (("stock",raw),("hoist",cand))}
        # Same tiles, input precision, order, bias rounding and output indexing.
        for ci,co,bk in ((64,64,32),(128,256,32),(512,512,32),(1024,512,64),(64,512,64)):
            rows={}
            for mode,kernel in ks.items():
                sig={"input":"*fp16","weight":"*fp16","bias":"*fp16","neighbor":"*u32",
                    "sorted_idx":"*i32","output":"*fp16","valid_kernel":"*i32","valid_kernel_seg":"*i32"}
                const={"N":131072,"LOGN":17,"Ci":ci,"Co":co,"V":27,"B1":32,"B2":64,"BK":bk,"HAS_BIAS":True,"allow_tf32":False}
                sig.update({k:"constexpr" for k in const})
                sig={k:sig[k] for k in kernel.arg_names}
                binary=triton.compile(ASTSource(kernel,sig,constexprs=const),target=GPUTarget("cuda",89,32),options={"num_warps":4,"num_stages":2})
                ptx=binary.asm["ptx"]
                rows[mode]={"bytes":len(binary.asm["cubin"]),"shared":binary.metadata.shared,
                    "global_load_instructions":ptx.count("ld.global"),"mma_instructions":ptx.count("mma.sync")}
            print("P34_SM89 "+json.dumps({"ci":ci,"co":co,"bk":bk,"metadata":rows,"compiled":True,"gpu_executed":False}),flush=True)
if __name__=="__main__":main()
