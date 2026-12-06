import itertools
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from runpod.sparse_partition import partitions, partitioned_conv, decoder_scope, should_partition
from runpod.decoder_memory import expand_c2s_pair, add_compact_skip
from runpod.decoder_runtime import patch_sparse_conv

ROOT = Path(__file__).resolve().parents[1]


def reference(feats, coords, shape, weight, bias, cache, dilation):
    """Independent dictionary convolution; tests full neighbor semantics."""
    lookup = {tuple(c): i for i,c in enumerate(coords.tolist())}
    result = feats.new_zeros((len(feats), weight.shape[0]))
    for i, (b,x,y,z) in enumerate(coords.tolist()):
        for a,c,d in itertools.product(range(3), repeat=3):
            j = lookup.get((b,x+(a-1)*dilation[0],y+(c-1)*dilation[1],z+(d-1)*dilation[2]))
            if j is not None:
                result[i] += weight[:,a,c,d] @ feats[j]
        if bias is not None:
            result[i] += bias
    return result, object()


class SparsePartitionTests(unittest.TestCase):
    def test_partition_coverage_and_bound(self):
        coords = np.array(list(itertools.product(range(2), range(9), range(5), range(4))), dtype=np.int32)
        coords = coords[np.random.default_rng(42).permutation(len(coords))]
        coords = coords[::2]
        coverage = []
        lookup = {tuple(c): i for i,c in enumerate(coords)}
        for ids, core in partitions(coords, (0,1,1,1), 60):
            self.assertLessEqual(len(ids),60)
            self.assertTrue(np.all(ids[:-1] < ids[1:]))
            tile = set(ids.tolist())
            for i in ids[core]:
                coverage.append(i)
                b,x,y,z = coords[i]
                for a,c,d in itertools.product(range(-1,2), repeat=3):
                    j = lookup.get((b,x+a,y+c,z+d))
                    if j is not None:
                        self.assertIn(j,tile)
        self.assertEqual(sorted(coverage), list(range(len(coords))))
        with self.assertRaises(RuntimeError):
            list(partitions(coords,(0,1,1,1),1))

    def test_reference_equivalence(self):
        torch.manual_seed(42)
        coords = torch.cartesian_prod(torch.arange(2),torch.arange(7),torch.arange(4),torch.arange(3)).int()
        coords = coords[torch.randperm(len(coords))][:100]
        feats = torch.randn(len(coords),3)
        weight = torch.randn(4,3,3,3,3).requires_grad_()
        bias = torch.randn(4).requires_grad_()
        shape = torch.Size([2,3,7,4,3])
        seen = []
        def counted(*args):
            seen.append(len(args[0]))
            self.assertFalse(args[0].requires_grad)
            self.assertFalse(args[3].requires_grad)
            self.assertFalse(args[4].requires_grad)
            return reference(*args)
        with torch.no_grad():
            for dilation in ((1,1,1),(2,1,1)):
                expected,_ = reference(feats,coords,shape,weight,bias,None,dilation)
                actual = partitioned_conv(feats,coords,shape,weight,bias,dilation,counted,cap=60)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertGreater(len(seen),2)
        self.assertLessEqual(max(seen),60)

    def test_scope_and_patch(self):
        from types import SimpleNamespace
        module = nn.Module().eval()
        fake = SimpleNamespace()
        class Feats:
            is_cuda=True
            def __len__(self): return 10
        fake.feats = Feats()
        @decoder_scope
        def call(self):
            return should_partition(self,fake)
        with patch.dict("os.environ",{"SPATIALA_SPARSE_PARTITION_THRESHOLD":"5"}):
            self.assertFalse(call(module))
            with torch.no_grad():
                self.assertFalse(should_partition(module,fake))
                self.assertTrue(call(module))
                self.assertFalse(should_partition(module,fake))
                self.assertFalse(call(module.train()))
        source=(ROOT/"trellis2/modules/sparse/conv/conv_flex_gemm.py").read_text()
        compile(patch_sparse_conv(source),"conv","exec")
        with self.assertRaises(ValueError):
            patch_sparse_conv(source+"\n")

    def test_c2s_exact(self):
        class Tensor:
            def __init__(self, feats, coords, shape):
                self.feats,self.coords,self._shape=feats,coords,shape
                self._scale=(1,1,1)
        torch.manual_seed(7)
        coords=torch.cartesian_prod(torch.arange(1),torch.arange(3),torch.arange(2),torch.arange(2)).int()
        h=Tensor(torch.randn(len(coords),64),coords,torch.Size([1,64]))
        x=Tensor(torch.randn(len(coords),16),coords,torch.Size([1,16]))
        sub=Tensor(torch.rand(len(coords),8)>.35,coords,None)
        sub.feats[0].zero_()
        norm=nn.LayerNorm(8)
        parent,child=sub.feats.nonzero().unbind(1)
        co=coords[parent].clone()
        co[:,1:]*=2
        for a in range(3):co[:,a+1]+=(child//(2**a)%2).int()
        with torch.no_grad(),patch.dict("os.environ",{"SPATIALA_DECODER_CHUNK_ROWS":"17"}):
            out,skip=expand_c2s_pair(h,x,sub,norm)
            torch.testing.assert_close(out.feats,F.silu(norm(h.feats.reshape(-1,8,8)[parent,child])))
            self.assertTrue(torch.equal(out.coords,co))
            self.assertEqual(out._scale,(.5,.5,.5))
            expected_skip=x.feats.reshape(-1,8,2)[parent,child]
            self.assertTrue(torch.equal(skip,expected_skip))
            expected=out.feats+expected_skip.repeat_interleave(4,dim=1)
            torch.testing.assert_close(add_compact_skip(out.feats.clone(),skip),expected,rtol=0,atol=0)

    @unittest.skipUnless(torch.cuda.is_available(),"requires real CUDA and FlexGEMM")
    def test_native_cuda(self):
        try:
            from flex_gemm.ops.spconv import sparse_submanifold_conv3d
        except ImportError:
            self.skipTest("FlexGEMM is not installed")
        torch.manual_seed(11)
        coords=torch.cartesian_prod(torch.arange(1),torch.arange(12),torch.arange(8),torch.arange(6)).int().cuda()
        coords=coords[torch.randperm(len(coords),device="cuda")[:450]].contiguous()
        feats=torch.randn(len(coords),32,device="cuda",dtype=torch.float16)
        weight=torch.randn(32,3,3,3,32,device="cuda",dtype=torch.float16)*.05
        bias=torch.randn(32,device="cuda",dtype=torch.float16)*.05
        shape=torch.Size([1,32,12,8,6])
        with torch.no_grad():
            expected,_=sparse_submanifold_conv3d(feats,coords,shape,weight,bias,None,(1,1,1))
            actual=partitioned_conv(feats,coords,shape,weight,bias,(1,1,1),sparse_submanifold_conv3d,cap=180)
            torch.testing.assert_close(actual,expected,rtol=2e-2,atol=2e-2)
