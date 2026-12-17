"""P35: use the stock complex multiply on an owned FP32 rotary buffer."""
import torch

def rotate(x,phases):
    if (torch.is_grad_enabled() or type(x) is not torch.Tensor or type(phases) is not torch.Tensor
        or x.dtype not in (torch.float16,torch.bfloat16)
        or phases.dtype!=torch.complex64 or x.device!=phases.device
        or x.ndim!=3 or phases.ndim!=2 or x.shape[-1]%2
        or phases.shape!=(x.shape[0],x.shape[-1]//2)):
        x_complex=torch.view_as_complex(x.float().reshape(*x.shape[:-1],-1,2))
        return torch.view_as_real(x_complex*phases.unsqueeze(-2)).reshape(*x.shape[:-1],-1).to(x.dtype)
    # Low-precision input guarantees float() creates private storage.
    # This uses the exact same complex multiply operator as stock.
    owned=torch.view_as_complex(x.float().reshape(*x.shape[:-1],-1,2))
    owned.mul_(phases.unsqueeze(-2))
    return torch.view_as_real(owned).reshape(*x.shape[:-1],-1).to(x.dtype)

def patch(src):
    a="        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))"
    if src.count(a)!=1:raise ValueError("unexpected RoPE anchor")
    src=src.replace(a,'''        import os
        if os.getenv("SPATIALA_ROPE_PRIVATE_BUFFER")=="1":
            from rope_private_candidate import rotate
            return rotate(x,phases)
'''+a,1)
    compile(src,"rope.py","exec");return src
