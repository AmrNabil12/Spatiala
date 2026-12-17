"""P27: reuse private FP32 normalization result, never alter arithmetic."""
import torch
from torch.nn import functional as F

def normalize(x,gamma,scale):
    a=F.normalize(x,dim=-1)
    if (torch.is_grad_enabled() or type(a) is not torch.Tensor
        or type(gamma) not in (torch.Tensor,torch.nn.Parameter)
        or a.dtype!=torch.promote_types(a.dtype,gamma.dtype)
        or torch.is_autocast_enabled(a.device.type)
        or a.ndim<2 or gamma.shape!=a.shape[-2:]):
        return a*gamma*scale
    a.mul_(gamma)
    a.mul_(scale)
    return a

def patch(src):
    anchor="        if isinstance(x, VarLenTensor):\n            x = x.replace(F.normalize(x.feats, dim=-1) * self.gamma * self.scale)\n        else:\n            x = F.normalize(x, dim=-1) * self.gamma * self.scale"
    if src.count(anchor)!=1:raise ValueError("unexpected normalization source")
    new="""        import os
        if os.getenv("SPATIALA_RMS_PRIVATE_BUFFER") == "1":
            from norm_storage_candidate import normalize
            if isinstance(x, VarLenTensor):
                x = x.replace(normalize(x.feats,self.gamma,self.scale))
            else:
                x = normalize(x,self.gamma,self.scale)
        else:
"""+'\n'.join('    '+l for l in anchor.splitlines())
    out=src.replace(anchor,new,1);compile(out,"modules.py","exec");return out
