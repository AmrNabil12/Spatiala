"""P33 fused pointwise transformer arithmetic with explicit intermediate rounding.
Offline SM89 compilation and CPU oracle only; native GPU equivalence is pending."""
import torch
import triton
import triton.language as tl

@triton.jit
def pointwise(X,Y,S,B,O,N,C:tl.constexpr,BLOCK:tl.constexpr,GATE:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    mask=i<N
    c=i%C
    a=tl.load(X+i,mask,other=0)
    s=tl.load(S+c)
    dtype=a.dtype
    # Stock PyTorch materializes the multiply in the original dtype before
    # performing the addition. Force that rounding, and disable FP fusion.
    if GATE:
        bias=tl.load(Y+i,mask,other=0).to(tl.float32)
    else:
        bias=tl.load(B+c).to(tl.float32)
    if dtype == tl.bfloat16:
        # Ada lowers some BF16 arithmetic through FMA instructions even
        # when contraction is disabled. Pin the two FP32 operations and the
        # intervening BF16 round explicitly instead of accepting that lowering.
        out=tl.inline_asm_elementwise(
            asm="""{
                .reg .f32 t,p;
                .reg .b16 r;
                mul.rn.f32 t,$1,$2;
                cvt.rn.bf16.f32 r,t;
                cvt.f32.bf16 p,r;
                add.rn.f32 t,p,$3;
                cvt.rn.bf16.f32 $0,t;
            }""",
            constraints="=h,f,f,f",args=[a.to(tl.float32),s.to(tl.float32),bias],
            dtype=tl.bfloat16,is_pure=True,pack=1)
    else:
        prod=(a.to(tl.float32)*s.to(tl.float32)).to(dtype).to(tl.float32)
        out=(bias+prod if GATE else prod+bias).to(dtype)
    tl.store(O+i,out,mask)

def reference(a,scale,bias,residual=None):
    rounded=(a.float()*scale.float()).to(a.dtype).float()
    return (rounded+bias.float() if residual is None else residual.float()+rounded).to(a.dtype)

def eligible(a,s,b):
    return (not torch.is_grad_enabled() and type(a) is torch.Tensor
        and a.is_cuda and a.ndim==2 and a.is_contiguous()
        and a.dtype in (torch.float16,torch.bfloat16)
        and type(s) is torch.Tensor and type(b) is torch.Tensor
        and s.shape==(1,a.shape[1]) and b.shape==(1,a.shape[1])
        and s.is_contiguous() and b.is_contiguous()
        and s.dtype==a.dtype and b.dtype==a.dtype and s.device==a.device and b.device==a.device
        and not torch.is_autocast_enabled(a.device.type)
        and a.numel()<2**31 and a.numel()>0)

def modulate(h,scale,shift):
    a=h.feats;s=1+scale
    if not (h.shape[0]==1 and eligible(a,s,shift)):return h*s+shift
    out=torch.empty_like(a)
    pointwise[(triton.cdiv(a.numel(),1024),)](a,a,s,shift,out,a.numel(),a.shape[1],1024,False,enable_fp_fusion=False)
    return h.replace(out)

def gate_add(x,h,gate):
    a=h.feats;r=x.feats
    if not (h.shape[0]==1 and x.shape[0]==1 and x._spatial_cache is h._spatial_cache
            and x.coords is h.coords and eligible(a,gate,gate)
            and type(r) is torch.Tensor and r.shape==a.shape and r.is_contiguous() and r.dtype==a.dtype and r.device==a.device):
        return x+h*gate
    out=torch.empty_like(a)
    pointwise[(triton.cdiv(a.numel(),1024),)](a,r,gate,gate,out,a.numel(),a.shape[1],1024,True,enable_fp_fusion=False)
    return x.replace(out)

def patch(src):
    for name in ("msa","mlp"):
        anchor=f"        h = h * (1 + scale_{name}) + shift_{name}"
        assert src.count(anchor)==2
        src=src.replace(anchor,f'''        import os
        if os.getenv("SPATIALA_FUSED_TRANSFORMER_POINTWISE")=="1" and not self.training:
            from fused_pointwise_candidate import modulate
            h = modulate(h,scale_{name},shift_{name})
        else:
'''+ "    "+anchor)
        anchor=f"        h = h * gate_{name}\n        x = x + h"
        assert src.count(anchor)==2
        src=src.replace(anchor,f'''        if os.getenv("SPATIALA_FUSED_TRANSFORMER_POINTWISE")=="1" and not self.training:
            from fused_pointwise_candidate import gate_add
            x = gate_add(x,h,gate_{name})
        else:
'''+ "\n".join("    "+l for l in anchor.splitlines()))
    compile(src,"modulated.py","exec");return src
