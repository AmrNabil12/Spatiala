"""P11: use FlexGEMM's existing no-backward path only in explicit no-grad CUDA inference.
CPU investigation only. Not imported by the accepted worker.
"""
import os
import torch

def forward_only(cls, feats, coords, shape, weight, bias=None, neighbor_cache=None, dilation=(1,1,1)):
    co,kw,kh,kd,ci=weight.shape
    assert feats.shape[-1]==ci
    if neighbor_cache is None:
        neighbor_cache=cls._compute_neighbor_cache(coords,shape,(kw,kh,kd),dilation,False)
    return cls._sparse_submanifold_conv_forward(feats,neighbor_cache,weight,bias),neighbor_cache

def patch(source):
    anchor="    return SubMConv3dFunction.apply(feats, coords, shape, neighbor_cache, weight, bias, dilation)"
    if source.count(anchor)!=1:raise ValueError("Unexpected FlexGEMM wrapper")
    # IMPORTANT: grad mode must be checked outside autograd.Function.forward.
    # It is disabled inside forward even during training, and needs_input_grad
    # still reflects requires_grad on parameters even under no_grad().
    replacement="""    import os
    if (os.getenv("SPATIALA_FLEXGEMM_FORWARD_ONLY") == "1"
            and not torch.is_grad_enabled() and feats.is_cuda and coords.is_cuda
            and feats.device == coords.device == weight.device
            and spconv.ALGORITHM in (Algorithm.MASKED_IMPLICIT_GEMM, Algorithm.MASKED_IMPLICIT_GEMM_SPLITK)
            and torch.cuda.current_stream(feats.device) == torch.cuda.default_stream(feats.device)):
        from flex_forward_cpu_candidate import forward_only
        return forward_only(SubMConv3dFunction, feats, coords, shape, weight, bias, neighbor_cache, dilation)
"""+anchor
    new=source.replace(anchor,replacement,1)
    compile(new,"submanifold_conv3d.py","exec")
    return new
