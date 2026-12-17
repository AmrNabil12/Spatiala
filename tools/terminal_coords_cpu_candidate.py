"""P17 exact coordinate-only terminal subdivision for cascade upsampling."""
import torch
from inference_cpu_candidates import subdivision_plan

def terminal_coords(block,h,initial):
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseResBlockC2S3d
    from trellis2.modules.sparse.spatial.spatial2channel import SparseChannel2Spatial
    if (torch.is_grad_enabled() or type(block) is not SparseResBlockC2S3d
            or type(block.updown) is not SparseChannel2Spatial or block.updown.factor!=2
            or not block.pred_subdiv or block.use_checkpoint or block.training
            or h._spatial_cache is initial._spatial_cache
            or h.get_spatial_cache("channel2spatial_2") is not None
            or any(m.training or m._forward_hooks or m._forward_pre_hooks for m in block.modules())):
        return None
    # The original block predicts subdivision directly from input h BEFORE
    # norm1, conv1, updown and conv2. Its returned features are unused by
    # SparseUnetVaeDecoder.upsample at this terminal scale.
    subdiv=block.to_subdiv(h)
    if subdiv.coords is not h.coords or subdiv.feats.shape!=(h.coords.shape[0],8):
        return None
    coords,_,_=subdivision_plan(h.coords,subdiv.feats>0,2)
    # Preserve stock behavior for degenerate empty outputs.
    return coords if coords.shape[0] else None

def patch(source):
    start=source.index("    def upsample(self, x: sp.SparseTensor, upsample_times: int)")
    body=source[start:]
    anchor="""                if i < len(self.blocks) - 1 and j == len(res) - 1:
                    h, sub = block(h)"""
    if body.count(anchor)!=1:raise ValueError("unexpected upsample anchor")
    body=body.replace(anchor,"""                if i < len(self.blocks) - 1 and j == len(res) - 1:
                    import os
                    if (os.getenv("SPATIALA_TERMINAL_COORDS_ONLY") == "1" and not self.training
                            and i + 1 == upsample_times and upsample_times >= 2):
                        from terminal_coords_cpu_candidate import terminal_coords
                        coords = terminal_coords(block,h,x)
                        if coords is not None:
                            return coords
                    h, sub = block(h)""",1)
    out=source[:start]+body;compile(out,"sparse_unet_vae.py","exec");return out
