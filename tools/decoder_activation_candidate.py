"""P36 reuse private normalized/MLP activations, preserving native SiLU."""
import torch
import torch.nn.functional as F

def silu_private(h):
    # Call sites exclusively follow a newly allocated norm result.
    a=h.feats
    if not torch.is_grad_enabled() and type(a) is torch.Tensor:
        return h.replace(F.silu(a,inplace=True))
    return h.replace(F.silu(a))

def mlp_private(mlp,a):
    if (torch.is_grad_enabled() or mlp.training or type(mlp) is not torch.nn.Sequential
        or len(mlp)!=3 or type(mlp[0]) is not torch.nn.Linear
        or type(mlp[1]) is not torch.nn.SiLU or type(mlp[2]) is not torch.nn.Linear
        or any(m._forward_hooks or m._forward_pre_hooks for m in mlp.modules())
        or any(m._backward_hooks for m in mlp.modules())
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks):
        return mlp(a)
    return mlp[2](F.silu(mlp[0](a),inplace=True))

def patch(src):
    # Restrict to actual decoder block classes and exact adjacent norm sites.
    start=src.index("class SparseResBlockC2S3d")
    end=src.index("class SparseUnetVaeEncoder",start)
    section=src[start:end]
    lines=section.splitlines(keepends=True)
    count=0
    for i,line in enumerate(lines):
        if line.strip()=="h = h.replace(F.silu(h.feats))":
            if i==0 or not any(x in lines[i-1] for x in ("self.norm1(","self.norm2(")):
                raise ValueError("SiLU input is not a private norm output")
            pad=line[:len(line)-len(line.lstrip())]
            lines[i]=pad+'''import os
'''+pad+'''if os.getenv("SPATIALA_DECODER_PRIVATE_SILU")=="1" and not self.training:
'''+pad+'''    from decoder_activation_candidate import silu_private
'''+pad+'''    h = silu_private(h)
'''+pad+'''else:
'''+ "    "+line
            count+=1
    if count<2:raise ValueError("missing C2S activation sites")
    section="".join(lines)
    a="        h = h.replace(self.mlp(h.feats))"
    if section.count(a)!=1:raise ValueError("unexpected ConvNeXt MLP")
    section=section.replace(a,'''        import os
        if os.getenv("SPATIALA_DECODER_PRIVATE_SILU")=="1" and not self.training:
            from decoder_activation_candidate import mlp_private
            h = h.replace(mlp_private(self.mlp,h.feats))
        else:
'''+ "    "+a,1)
    out=src[:start]+section+src[end:]
    compile(out,"sparse_unet_vae.py","exec");return out
