"""P17 compare actual decoder upsample implementation and terminal-only path.
Identical CPU convolution surrogate in both variants; no CUDA speed claim."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import torch
from inference_runtime_probe import setup
from terminal_coords_cpu_candidate import patch
from inference_cpu_candidates import subdivision_plan
from weight_loading_cpu_candidate import stock_load
from safetensors.torch import load_file
import hashlib

ROOT=Path(__file__).resolve().parents[1]

def main():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"trellis2";shutil.copytree(ROOT/"trellis2",root)
        path=root/"models/sc_vaes/sparse_unet_vae.py";path.write_text(patch(path.read_text()))
        setup(root)
        import flex_gemm.ops.spconv as sc
        base=sc.sparse_submanifold_conv3d
        count=[0]
        def conv(*a,**kw):
            count[0]+=1;return base(*a,**kw)
        sc.sparse_submanifold_conv3d=conv
        from trellis2.modules.sparse.basic import SparseTensor
        from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
        torch.set_num_threads(4)
        torch.manual_seed(170)
        model=SparseUnetVaeDecoder(out_channels=7,model_channels=[64,64,64,64,64],latent_channels=8,
                num_blocks=[1,2,1,1,0],block_type=["SparseConvNeXtBlock3d"]*5,
                up_block_type=["SparseResBlockC2S3d"]*4,block_args=[{}]*5,pred_subdiv=True,use_fp16=False).eval()
        # Keep sparse occupancy nonempty at intermediate scales, but make the
        # final mask data-dependent (including multiple selected children).
        for level in model.blocks[:-1]:
            block=level[-1]
            with torch.no_grad():
                block.to_subdiv.weight.mul_(.3)
                block.to_subdiv.bias.copy_(torch.tensor([3.,2.,-3.,-2.,-3.,-2.,-3.,-2.]))
                block.conv2.weight.normal_(0,.02)
        checks=0;removed=0;maxchildren=0
        for batch in (1,2):
            for n in (1,7,31):
                for steps in (1,2,3,4):
                    coords=torch.zeros(batch*n,4,dtype=torch.int32)
                    coords[:,0]=torch.arange(batch).repeat_interleave(n)
                    coords[:,1]=torch.arange(n).repeat(batch)
                    feats=torch.randn(batch*n,8)
                    with torch.no_grad():
                        os.environ["SPATIALA_TERMINAL_COORDS_ONLY"]="0";count[0]=0
                        a=model.upsample(SparseTensor(feats.clone(),coords.clone(),torch.Size([batch,8])),steps)
                        oldcount=count[0]
                        os.environ["SPATIALA_TERMINAL_COORDS_ONLY"]="1";count[0]=0
                        b=model.upsample(SparseTensor(feats.clone(),coords.clone(),torch.Size([batch,8])),steps)
                        assert torch.equal(a,b) and a.dtype==b.dtype and a.stride()==b.stride()
                        assert oldcount-count[0]==(2 if steps>=2 else 0),(steps,oldcount,count[0])
                        for resolution in (1536,1408,1280,1024):
                            def quant(x):
                                return torch.cat([x[:,:1],((x[:,1:]+.5)/512*(resolution//16)).int()],1).unique(dim=0)
                            assert torch.equal(quant(a),quant(b))
                        removed+=oldcount-count[0];maxchildren=max(maxchildren,len(a));checks+=1
        print("P17_COORDS "+json.dumps({"cases":checks,"exact":True,"convolution_calls_avoided":removed,
            "max_children":maxchildren,"adaptive_quantization_exact":True}),flush=True)
        # Larger terminal block timing with stock convolution surrogate. Both
        # implementations use identical learned subdivision linear operation.
        n=20000
        coords=torch.zeros(n,4,dtype=torch.int32);coords[:,1]=torch.arange(n)
        feats=torch.randn(n,64)
        block=model.blocks[-2][-1]
        times=[]
        from terminal_coords_cpu_candidate import terminal_coords
        with torch.no_grad():
            for mode in ("stock","candidate"):
                row=[]
                for _ in range(3):
                    inp=SparseTensor(feats.clone(),coords.clone(),torch.Size([1,64]))
                    initial=SparseTensor(feats[:1].clone(),coords[:1].clone(),torch.Size([1,64]))
                    t=time.perf_counter()
                    out=block(inp)[0].coords if mode=="stock" else terminal_coords(block,inp,initial)
                    row.append(time.perf_counter()-t)
                    if mode=="stock":ref=out
                    else:assert torch.equal(ref,out)
                times.append(sorted(row)[1])
        print("P17_TERMINAL "+json.dumps({"parents":n,"children":len(ref),"stock_s":times[0],
            "candidate_s":times[1],"exact":True,"note":"CPU convolution surrogate, not CUDA estimate"}),flush=True)
if __name__=="__main__":main()
