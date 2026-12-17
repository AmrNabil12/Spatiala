"""P24: defer child residual gather until it is used, and avoid repeat_interleave."""
import torch

def eligible(block,h,x,sub):
    return (not torch.is_grad_enabled() and not block.training and not block.use_checkpoint
        and sub is not None and sub.feats.dtype==torch.bool
        and h.coords is x.coords and sub.coords is x.coords
        and h.get_spatial_cache("channel2spatial_2") is None
        and x.get_spatial_cache("channel2spatial_2") is None
        and type(block.updown).__name__=="SparseChannel2Spatial" and block.updown.factor==2
        and not block.updown._forward_hooks and not block.updown._forward_pre_hooks
        and not block.conv2._forward_hooks and not block.conv2._forward_pre_hooks)

def residual_add(block,h,x):
    a,b=h.feats,x.feats
    if (torch.is_grad_enabled() or block.training or not a.is_contiguous() or not b.is_contiguous()
        or a.ndim!=2 or b.ndim!=2 or a.shape[0]!=b.shape[0] or not b.shape[1]
        or a.shape[1]%b.shape[1] or a.dtype!=b.dtype or a.device!=b.device):
        return h+block.skip_connection(x)
    ratio=a.shape[1]//b.shape[1]
    if ratio!=block.out_channels//(block.channels//8):return h+block.skip_connection(x)
    out=h.replace((a.view(a.shape[0],b.shape[1],ratio)+b.unsqueeze(-1)).view_as(a))
    out._spatial_cache=h._SparseTensor__merge_sparse_cache(x)
    return out

def patch(src):
    start=src.index("class SparseResBlockC2S3d")
    end=src.index("class SparseConvNeXtBlock3d",start)
    body=src[start:end]
    a=body.index("        import os\n        if (os.getenv(\"SPATIALA_C2S_INDEX_REUSE\")")
    b=body.index("        if self.pred_subdiv:\n            return h, subdiv",a)
    old=body[a:b]
    assert "offload_residual(x)" in old and "restore_residual(x, residual_device)" in old
    new='''        import os
        from residual_cpu_candidate import eligible, residual_add
        if (os.getenv("SPATIALA_DEFER_RESIDUAL") == "1"
                and os.getenv("SPATIALA_C2S_INDEX_REUSE") == "1"
                and eligible(self,h,x,subdiv_binarized)):
            from inference_cpu_candidates import subdivision_pair
            with subdivision_pair():
                h = self.updown(h, subdiv_binarized)
                h = h.replace(self.norm2(h.feats))
                h = h.replace(F.silu(h.feats))
                h = self.conv2(h)
                release_backward_workspace(h)
                x = self.updown(x, subdiv_binarized)
            h = residual_add(self,h,x)
        else:
'''+''.join("    "+l if l.strip() else l for l in old.splitlines(keepends=True))
    out=src[:start]+body[:a]+new+body[b:]+src[end:]
    compile(out,"sparse_unet_vae.py","exec")
    return out
