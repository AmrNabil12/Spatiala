"""CPU test using the actual TRELLIS sparse tensor and decoder constructor.
No native convolution execution is claimed; flex_gemm import is stubbed for CPU.
"""
import json
import os
from pathlib import Path
import statistics
import sys
import time
import types
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
# Avoid top-level trellis2 renderer imports (CUDA dependencies).
for name,path in [("trellis2",ROOT/"trellis2"),("trellis2.modules",ROOT/"trellis2/modules")]:
    module=types.ModuleType(name);module.__path__=[str(path)];sys.modules[name]=module
from trellis2.modules.sparse.basic import SparseTensor
from trellis2.modules.sparse.spatial.spatial2channel import SparseChannel2Spatial
from inference_cpu_candidates import *

torch.set_num_threads(4)
torch.manual_seed(42)

def exact(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and a.stride()==b.stride(), (a.shape,b.shape,a.stride(),b.stride())
    # Compare bytes, including signed zeros/NaN payloads.
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

def measure(fn,reps=5):
    fn()
    times=[]
    for _ in range(reps):
        start=time.perf_counter();result=fn();times.append(time.perf_counter()-start)
        del result
    return statistics.median(times)

def stock_plan(coords,mask,factor):
    n=mask.sum(-1);subidx=mask.nonzero()[:,-1]
    new=coords.clone().detach();new[:,1:]*=factor
    new=torch.repeat_interleave(new,n,dim=0,output_size=subidx.shape[0])
    for i in range(coords.shape[-1]-1):new[:,i+1]+=subidx//factor**i%factor
    idx=torch.repeat_interleave(torch.arange(len(coords),device=coords.device),n,output_size=subidx.shape[0])
    return new,idx,subidx

def decoder_test():
    checks=0
    with torch.no_grad():
        for factor in (2,3):
            for n in (0,1,31,4096,65536):
                for dtype in (torch.int32,torch.int64):
                    coords=torch.randint(0,64,(n,4),dtype=dtype)
                    for density in (0.,.1,.5,1.):
                        mask=torch.rand(n,factor**3)<density
                        old=stock_plan(coords,mask,factor)
                        new=subdivision_plan(coords,mask,factor)
                        for a,b in zip(old,new): exact(a,b.contiguous())
                        if n:
                            for ftype in (torch.float32,torch.float16,torch.bfloat16):
                                feats=torch.randn(n,factor**3*8).to(ftype)
                                x=SparseTensor(feats,coords,torch.Size([64,feats.shape[1]]))
                                sub=SparseTensor(mask,coords,torch.Size([64,mask.shape[1]]))
                                orig=SparseChannel2Spatial(factor)(x,sub)
                                newf=feats.reshape(n*factor**3,-1)[new[1]*factor**3+new[2]]
                                exact(orig.coords,new[0]);exact(orig.feats,newf)
                        checks+=1
        coords=torch.randint(0,128,(65536,4),dtype=torch.int32)
        mask=torch.rand(len(coords),8)<.6
        with subdivision_pair():
            first=paired_subdivision_plan(coords,mask,2)
            assert paired_subdivision_plan(coords,mask,2) is first
            mask[0,0]=~mask[0,0]
            changed=paired_subdivision_plan(coords,mask,2)
            assert changed is not first
            for a,b in zip(stock_plan(coords,mask,2),changed): exact(a,b.contiguous())
        with subdivision_pair():assert paired_subdivision_plan(coords,mask,2) is not changed
        def old_pair():return stock_plan(coords,mask,2),stock_plan(coords,mask,2)
        def new_pair():
            with subdivision_pair():return paired_subdivision_plan(coords,mask,2),paired_subdivision_plan(coords,mask,2)
        print("P5_RESULT "+json.dumps({"cases":checks,"parents":len(coords),"children":int(mask.sum()),"stock_pair_s":measure(old_pair),"optimized_pair_s":measure(new_pair)}),flush=True)

def broadcast_test():
    checks=0
    for batch in (1,2,3):
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for n in (1,17,4096):
                coords=torch.zeros(batch*n,4,dtype=torch.int32)
                coords[:,0]=torch.arange(batch).repeat_interleave(n)
                feats=torch.randn(batch*n,128).to(dtype)
                x=SparseTensor(feats,coords,torch.Size([batch,128]))
                for operand in (torch.randn(batch,128).to(dtype),torch.randn(1,128).to(dtype),torch.tensor(.25,dtype=dtype),torch.randn(batch,1).to(dtype)):
                    new=single_batch_operand(x,operand)
                    exact((x*operand).feats,feats*new);exact((x+operand).feats,feats+new)
                    checks+=2
    n,c=42844,1024
    x=SparseTensor(torch.randn(n,c,dtype=torch.float16),torch.zeros(n,4,dtype=torch.int32),torch.Size([1,c]))
    scale=torch.randn(1,c,dtype=x.dtype);shift=torch.randn(1,c,dtype=x.dtype)
    stock=lambda:(x*scale+shift).feats
    opt=lambda:x.feats*single_batch_operand(x,scale)+single_batch_operand(x,shift)
    exact(stock(),opt())
    print("P6_BROADCAST "+json.dumps({"cases":checks,"tokens":n,"channels":c,"stock_s":measure(stock),"optimized_s":measure(opt),"avoided_bytes_per_two_operands":n*c*2*2}),flush=True)

def kv_test():
    # Actual nn.Linear, identical weight/data/dtype, no attention backend swap.
    layer=nn.Linear(256,512).eval()
    pos=torch.randn(1,1024,256);neg=torch.zeros_like(pos)
    with torch.no_grad():
        with sampling_cache() as stats:
            for _ in range(12):
                for context in (pos,neg):
                    exact(layer(context),projected_condition(layer,context))
            assert stats["hits"]==22 and stats["misses"]==2
            pos.add_(1)
            exact(layer(pos),projected_condition(layer,pos))
            layer.weight.add_(.01)
            exact(layer(pos),projected_condition(layer,pos))
        with sampling_cache(max_bytes=1) as stats:
            projected_condition(layer,pos);projected_condition(layer,pos)
            assert stats["hits"]==0 and stats["bytes"]==0
        with sampling_cache() as stats:
            src=torch.randn(1,8,256)
            a=cast_condition(src,torch.float16,lambda x,d:x.type(d))
            b=cast_condition(src,torch.float16,lambda x,d:x.type(d))
            assert a is b
            exact(a,src.half())
        layers=[nn.Linear(256,512).eval() for _ in range(8)]
        def stock():
            for _ in range(12):
                for m in layers:
                    for cond in (pos,neg):m(cond)
        def opt():
            with sampling_cache() as stats:
                for _ in range(12):
                    for m in layers:
                        for cond in (pos,neg):projected_condition(m,cond)
                return dict(stats,entries=None)
        stats=opt()
        print("P6_KV "+json.dumps({"calls":192,"hits":stats["hits"],"misses":stats["misses"],"accounted_bytes":stats["bytes"],"stock_s":measure(stock,3),"optimized_s":measure(opt,3)}),flush=True)

def loading_test():
    # Use actual decoder constructor and native backend's Python initializer,
    # stub only the flex_gemm import and GPU convolution implementation.
    fg=types.ModuleType("flex_gemm");fg.__path__=[]
    ops=types.ModuleType("flex_gemm.ops");ops.__path__=[]
    spconv=types.ModuleType("flex_gemm.ops.spconv")
    def unavailable(*a,**kw):raise RuntimeError("GPU convolution not tested")
    spconv.sparse_submanifold_conv3d=unavailable
    fg.ops=ops;ops.spconv=spconv
    sys.modules.update({"flex_gemm":fg,"flex_gemm.ops":ops,"flex_gemm.ops.spconv":spconv})
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    def factory():
        return SparseUnetVaeDecoder(out_channels=6,model_channels=[256,128,64],latent_channels=32,
            num_blocks=[2,3,0],block_type=["SparseConvNeXtBlock3d"]*3,
            up_block_type=["SparseResBlockC2S3d"]*2,block_args=[{}]*3,pred_subdiv=False,use_fp16=True)
    source=factory();state={k:v.clone() for k,v in source.state_dict().items()}
    def stock():
        model=factory();model.load_state_dict(state,strict=True);return model
    def opt():return meta_load_complete(factory,state)
    a,b=stock(),opt()
    assert b is not None
    for k,v in a.state_dict().items():exact(v,b.state_dict()[k])
    partial=dict(state);partial.pop(next(iter(partial)))
    assert meta_load_complete(factory,partial) is None
    class Hidden(nn.Module):
        def __init__(self):
            super().__init__();self.p=nn.Parameter(torch.randn(4));self.freqs=torch.arange(4.)
    assert meta_load_complete(Hidden,Hidden().state_dict()) is None
    print("P7_LOAD "+json.dumps({"parameters":sum(p.numel() for p in a.parameters()),"state_tensors":len(state),"exact":True,"stock_s":measure(stock,3),"meta_s":measure(opt,3),"partial_rejected":True,"hidden_meta_rejected":True}),flush=True)

if __name__=="__main__":
    decoder_test();broadcast_test();kv_test();loading_test()
