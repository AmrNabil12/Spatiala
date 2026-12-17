import unittest
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from runpod.texture_decoder_precision import halo_plan, reference_conv, block_mode, metrics

class Sparse:
    def __init__(self,feats,coords):
        self.feats,self.coords=feats,coords
    def replace(self,feats):
        return Sparse(feats,self.coords)

class PrecisionTests(unittest.TestCase):
    def test_reference_matches_dense_conv_asymmetric_weights(self):
        rng=torch.Generator().manual_seed(42)
        grid=torch.cartesian_prod(torch.arange(5),torch.arange(4),torch.arange(3))
        grid=grid[torch.rand(len(grid),generator=rng)>.3]
        coords=torch.cat((torch.zeros(len(grid),1,dtype=torch.long),grid),1)
        feats=torch.randn(len(grid),3,generator=rng)
        w=torch.randn(4,3,3,3,3,generator=rng)
        bias=torch.randn(4,generator=rng)
        module=SimpleNamespace(weight=w,bias=bias,dilation=(1,1,1))
        out=reference_conv(module,Sparse(feats,coords)).feats
        dense=torch.zeros(1,3,5,4,3)
        dense[0,:,grid[:,0],grid[:,1],grid[:,2]]=feats.T
        expected=F.conv3d(dense,w.permute(0,4,1,2,3),bias,padding=1)
        expected=expected[0,:,grid[:,0],grid[:,1],grid[:,2]].T
        torch.testing.assert_close(out,expected,atol=2e-5,rtol=2e-5)
        half=reference_conv(SimpleNamespace(weight=w.half(),bias=bias.half(),dilation=(1,1,1)),
                            Sparse(feats.half(),coords)).feats
        self.assertEqual(half.dtype,torch.float16)

    def test_halo_odd_bounds(self):
        inputs,transitions=halo_plan((7,9,11,18,20,22),[2,3])
        self.assertEqual(inputs[-1],(4,6,8,21,23,25))
        self.assertEqual(transitions[0],(0,1,2,12,13,14))
        self.assertEqual(inputs[0],(0,0,0,14,15,16))

    def test_exact_parameter_storage_restoration_on_exception(self):
        block=torch.nn.Linear(2,3).half()
        ptr=block.weight.data_ptr()
        old=block.weight.detach().clone()
        with self.assertRaises(RuntimeError):
            with block_mode(block,"reference_fp32"):
                self.assertEqual(block.weight.dtype,torch.float32)
                raise RuntimeError("test")
        self.assertEqual(block.weight.data_ptr(),ptr)
        self.assertTrue(torch.equal(block.weight,old))

    def test_dark_mask_metrics(self):
        a=np.array([[0.01,0.02,0.03],[.5,.5,.5]])
        b=np.array([[.5,.5,.5],[.5,.5,.5]])
        self.assertEqual(metrics(a,b)["dark_mask_disagreements"],1)
