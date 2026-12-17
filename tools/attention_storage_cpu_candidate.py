"""CPU-tested candidates for reducing sparse attention allocation and metadata overhead."""
import torch
from inference_cpu_candidates import _SAMPLE,memo

def repack(qkv,q,k,v):
    packed=qkv.feats
    qf,kf,vf=q.feats,k.feats,v.feats
    def stock():return qkv.replace(torch.stack([qf,kf,vf],dim=1))
    if torch.is_grad_enabled() or not packed.is_contiguous() or packed.ndim!=4 or packed.shape[1]!=3:
        return stock()
    if any(t.dtype!=packed.dtype or t.device!=packed.device or t.shape!=packed[:,0].shape for t in (qf,kf,vf)):
        return stock()
    # Only overwrite the private, newly allocated projection buffer when Q/K
    # have already been materialized elsewhere and V is the original slice.
    ptr=packed.untyped_storage().data_ptr()
    if any(t.untyped_storage().data_ptr()==ptr for t in (qf,kf)):
        return stock()
    ref=packed[:,2]
    if (vf.untyped_storage().data_ptr()!=ptr or vf.storage_offset()!=ref.storage_offset()
            or vf.stride()!=ref.stride()):
        return stock()
    packed[:,0].copy_(qf)
    packed[:,1].copy_(kf)
    return qkv

def flash_offsets(lengths,device):
    def stock():
        return torch.cat([torch.tensor([0]),torch.cumsum(torch.tensor(lengths),dim=0)]).int().to(device)
    scope=_SAMPLE.get()
    if scope is None or torch.is_grad_enabled():return stock()
    return memo(scope,("flash_offsets",str(device),tuple(lengths)),(),stock)

def patch_attention(src):
    anchor="                qkv = qkv.replace(torch.stack([q.feats, k.feats, v.feats], dim=1))"
    if src.count(anchor)!=1:raise ValueError("unexpected QKV anchor")
    out=src.replace(anchor,"""                import os
                if os.getenv("SPATIALA_REUSE_QKV_STORAGE") == "1":
                    from attention_storage_cpu_candidate import repack
                    qkv = repack(qkv,q,k,v)
                else:
"""+ "    "+anchor,1)
    compile(out,"modules.py","exec");return out

def patch_metadata(src):
    start=src.index("    elif config.ATTN == 'flash_attn':")
    end=src.index("    elif config.ATTN == 'flash_attn_3':",start)
    body=src[start:end]
    for var in ("q","kv"):
        anchor=f"torch.cat([torch.tensor([0]), torch.cumsum(torch.tensor({var}_seqlen), dim=0)]).int().to(device)"
        if body.count(anchor)!=1:raise ValueError("unexpected metadata anchor")
        body=body.replace(anchor,f"flash_offsets({var}_seqlen,device)",1)
    # Only replace the FlashAttention 2 branch, retain the exact original
    # calculation in fallback and never change the selected backend.
    body=body.replace("        cu_seqlens_q =", """        import os
        if os.getenv("SPATIALA_FLASH_METADATA_REUSE") == "1":
            from attention_storage_cpu_candidate import flash_offsets
        else:
            def flash_offsets(lengths,device):
                return torch.cat([torch.tensor([0]),torch.cumsum(torch.tensor(lengths),dim=0)]).int().to(device)
        cu_seqlens_q =""",1)
    out=src[:start]+body+src[end:]
    compile(out,"full_attn.py","exec");return out
