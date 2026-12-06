"""Optional real-device qualification of the exact installed FlexGEMM path."""
import logging
import torch

if __package__:
    from .sparse_partition import partitioned_conv
else:
    from sparse_partition import partitioned_conv

LOG = logging.getLogger(__name__)


@torch.no_grad()
def validate_native_partition():
    import flex_gemm
    from flex_gemm.ops.spconv import sparse_submanifold_conv3d
    from trellis2.modules.sparse.conv import config

    flex_gemm.ops.spconv.set_algorithm(config.FLEX_GEMM_ALGO)
    flex_gemm.ops.spconv.set_hashmap_ratio(config.FLEX_GEMM_HASHMAP_RATIO)
    rng = torch.Generator(device="cuda").manual_seed(42)
    coords = torch.cartesian_prod(torch.arange(2),torch.arange(12),torch.arange(8),torch.arange(6)).int().cuda()
    # Deterministic sparse holes and non-lexicographic order, but keep batches contiguous.
    blocks = []
    for batch in range(2):
        part = coords[coords[:,0] == batch]
        order = torch.randperm(len(part),generator=rng,device="cuda")[:450]
        blocks.append(part[order])
    coords = torch.cat(blocks).contiguous()
    shape = torch.Size([2,32,12,8,6])
    feats = torch.randn(len(coords),32,device="cuda",dtype=torch.float16,generator=rng)
    weight = (torch.randn(32,3,3,3,32,device="cuda",dtype=torch.float16,generator=rng)*.05).requires_grad_()
    bias = (torch.randn(32,device="cuda",dtype=torch.float16,generator=rng)*.05).requires_grad_()
    for dilation in ((1,1,1),(2,1,1)):
        expected, cache = sparse_submanifold_conv3d(feats,coords,shape,weight,bias,None,dilation)
        del cache
        detached, cache = sparse_submanifold_conv3d(feats,coords,shape,weight.detach(),bias.detach(),None,dilation)
        del cache
        torch.testing.assert_close(detached,expected,rtol=2e-2,atol=2e-2)
        for cap in (250,400):
            actual = partitioned_conv(feats,coords,shape,weight,bias,dilation,sparse_submanifold_conv3d,cap=cap)
            torch.testing.assert_close(actual,expected,rtol=2e-2,atol=2e-2)
            LOG.info("Native partition parity: dilation=%s cap=%d max_abs_error=%.6g",
                     dilation,cap,(actual-expected).abs().max().item())
    torch.cuda.synchronize()
    LOG.info("Native FlexGEMM partition and forward-only map validation PASSED")
