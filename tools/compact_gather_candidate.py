"""P28 compact index_select for newly generated subdivision mappings.
No changes to coordinate generation, convolution or numeric results."""
import torch
from inference_cpu_candidates import _PAIR,version

def gather(x_feats,idx,subidx,factor):
    # New mappings originate from boolean nonzero, so 0<=idx<N and
    # 0<=subidx<factor. Cache-based/external indices stay on stock path.
    if (torch.is_grad_enabled() or factor!=8 or x_feats.ndim!=2 or not x_feats.is_contiguous()
        or x_feats.shape[0]>=2**31 or idx.dtype!=torch.int64 or subidx.dtype!=torch.int64
        or idx.shape!=subidx.shape or idx.ndim!=1 or idx.device!=x_feats.device or subidx.device!=idx.device):
        return x_feats[idx*factor+subidx]
    scope=_PAIR.get();iv,sv=version(idx),version(subidx)
    key=("p28_linear",id(idx),iv,id(subidx),sv,factor)
    use_cache=scope is not None and iv is not None and sv is not None and idx.numel()*4<=128*1024**2
    entry=scope.get(key) if use_cache else None
    if entry is None:
        # Exact integer arithmetic within the proven int32 range. Each call
        # owns its index until the gather is queued on the same stream.
        linear=idx.to(torch.int32)
        linear.mul_(factor).add_(subidx.to(torch.int32))
        if use_cache:scope[key]=(idx,subidx,linear)
    else:linear=entry[2]
    return torch.index_select(x_feats,0,linear)

def patch(src):
    anchor="        new_feats = x_feats[idx * self.factor ** DIM + subidx]"
    if src.count(anchor)!=1:raise ValueError("unexpected C2S gather source")
    new="""        import os
        if (os.getenv("SPATIALA_C2S_COMPACT_GATHER")=="1" and not self.training
                and not torch.is_grad_enabled() and cache is None and subdivision is not None
                and subdivision.feats.dtype==torch.bool
                and os.getenv("SPATIALA_C2S_INDEX_REUSE")=="1"):
            from compact_gather_candidate import gather
            new_feats = gather(x_feats,idx,subidx,self.factor ** DIM)
        else:
"""+ "    "+anchor
    out=src.replace(anchor,new,1);compile(out,"spatial2channel.py","exec");return out
