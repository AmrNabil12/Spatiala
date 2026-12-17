import json,hashlib,torch,triton
from pathlib import Path
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from fused_pointwise_candidate import pointwise,reference,patch
ROOT=Path(__file__).resolve().parents[1]
def main():
    torch.manual_seed(42);torch.set_num_threads(4)
    patch((ROOT/"trellis2/modules/sparse/transformer/modulated.py").read_text())
    cases=0
    for dtype in (torch.float16,torch.bfloat16):
        for c in (64,512,1536):
            for n in (1,13,2048):
                for amplitude in (.001,1.,30.):
                    a=(torch.randn(n,c)*amplitude).to(dtype)
                    scale=(torch.randn(1,c)*amplitude).to(dtype)
                    bias=torch.randn(1,c).to(dtype);r=torch.randn(n,c).to(dtype)
                    s=1+scale
                    for x,y in ((a*s+bias,reference(a,s,bias)),(r+a*scale,reference(a,scale,bias,r))):
                        assert torch.equal(x.view(torch.uint8),y.view(torch.uint8))
                        cases+=1
    print("P33_ORACLE "+json.dumps({"cases":cases,"exact":True,"actual_cuda_execution":False}),flush=True)
    for dtype in ("fp16","bf16"):
        for gate in (False,True):
            sig={name:"*"+dtype for name in ("X","Y","S","B","O")}
            sig.update(N="i32",C="constexpr",BLOCK="constexpr",GATE="constexpr")
            ast=ASTSource(pointwise,sig,constexprs={"C":1536,"BLOCK":1024,"GATE":gate})
            compiled=triton.compile(ast,target=GPUTarget("cuda",89,32),options={"enable_fp_fusion":False})
            ptx=compiled.asm["ptx"];assert "fma." not in ptx
            # Low-precision intermediate must actually survive compilation.
            # LLVM may lower exact FP32-multiply-and-round to a native
            # packed half/bfloat multiply. In either representation require
            # a low-precision rounding operation between multiply and add.
            ops=[l.strip() for l in ptx.splitlines() if any(k in l for k in ("mul.","add.","cvt.","fma."))]
            print("P33_PTX "+json.dumps({"dtype":dtype,"gate":gate,"ops":ops}),flush=True)
            low="bf16" if dtype=="bf16" else "f16"
            conv=sum("cvt" in l and low in l and "f32" in l for l in ops)
            direct=any("mul." in l and low in l for l in ops) and any("add." in l and low in l for l in ops)
            assert conv>=2 or direct,ops
            binary=compiled.asm["cubin"]
            print("P33_SM89 "+json.dumps({"dtype":dtype,"gate":gate,"cubin_bytes":len(binary),"sha256":hashlib.sha256(binary).hexdigest(),"compiled":True,"no_fma":True}),flush=True)
if __name__=="__main__":main()
