"""P37 row-chunk FP32 decoder normalization with unchanged native reductions.
The output allocation is full-size; only FP32 temporaries are bounded."""
import torch

def chunked(norm,x,rows=65536):
    if (torch.is_grad_enabled() or norm.training or type(x) is not torch.Tensor
        or x.ndim!=2 or not x.is_contiguous()
        or x.dtype not in (torch.float16,torch.bfloat16)
        or x.shape[0]<=rows or tuple(norm.normalized_shape)!=(x.shape[1],)
        or norm._forward_hooks or norm._forward_pre_hooks
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or any(t is not None and (t.dtype!=torch.float32 or t.device!=x.device) for t in (norm.weight,norm.bias))):
        return norm(x)
    out=torch.empty_like(x)
    for start in range(0,x.shape[0],rows):
        stop=min(start+rows,x.shape[0])
        out[start:stop].copy_(norm(x[start:stop]))
    return out

def patch(src):
    start=src.index("class SparseResBlockC2S3d")
    end=src.index("class SparseUnetVaeEncoder",start)
    section=src[start:end]
    # All call sites use the same LayerNorm32 class and its same parameters.
    import re
    pattern=r"self\.(norm[12]?)([\(])([xh]\.feats)\)"
    def replace(m):
        return f"_p37_norm(self.{m[1]},{m[3]})"
    section,n=re.subn(pattern,replace,section)
    if n<3:raise ValueError("missing decoder normalization sites")
    helper='''def _p37_norm(norm,x):
    import os
    if os.getenv("SPATIALA_DECODER_CHUNKED_NORM")=="1":
        from decoder_norm_chunk_candidate import chunked
        return chunked(norm,x)
    return norm(x)


'''
    out=src[:start]+helper+section+src[end:]
    compile(out,"sparse_unet_vae.py","exec");return out
