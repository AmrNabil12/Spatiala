"""Run the actual pinned FlexGEMM Python code with CPU stand-ins for native kernels.
Tests dispatch semantics, forward cache data and exact output on a deterministic
synthetic convolution. Does not test native CUDA speed or kernel equality.
"""
import argparse
import importlib.util
import enum
import json
import sys
import types
import torch
from flex_forward_cpu_candidate import forward_only,patch

def package(name):
    m=types.ModuleType(name);m.__path__=[];sys.modules[name]=m;return m

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",required=True);a=p.parse_args()
    from pathlib import Path
    path=Path(a.source)/"flex_gemm/ops/spconv/submanifold_conv3d.py"
    src=path.read_text();patch(src)
    fg=package("flex_gemm");ops=package("flex_gemm.ops");sp=package("flex_gemm.ops.spconv")
    utils=package("flex_gemm.ops.utils");kernels=package("flex_gemm.kernels")
    fg.ops=ops;fg.kernels=kernels;ops.spconv=sp;ops.utils=utils
    class Algorithm(enum.Enum):
        EXPLICIT_GEMM=1;IMPLICIT_GEMM=2;IMPLICIT_GEMM_SPLITK=3
        MASKED_IMPLICIT_GEMM=4;MASKED_IMPLICIT_GEMM_SPLITK=5
    sp.Algorithm=Algorithm;sp.ALGORITHM=Algorithm.MASKED_IMPLICIT_GEMM;sp.HASHMAP_RATIO=2
    utils.init_hashmap=lambda *a:(None,None)
    class FakeCudaCoords(torch.Tensor):
        @property
        def is_cuda(self):return True
    state={"bwd":0,"fwd":0,"map":0,"callback":0}
    def codes(nm):
        g=torch.zeros(len(nm),dtype=torch.int64)
        for j in range(nm.shape[1]):g|=(nm[:,j]!=0xffffffff).long()<<j
        b=g.clone()
        for j in range(1,nm.shape[1]):b^=g>>j
        return g.int(),torch.argsort(b.int())
    def map_(*args):
        state["map"]+=1
        return nm
    def bwd(nm):
        state["bwd"]+=1
        g,i=codes(nm)
        pairs=(nm.T!=0xffffffff).nonzero()
        return g,i,pairs[:,1].int(),nm.T[nm.T!=0xffffffff].int(),torch.cat([torch.zeros(1,dtype=torch.int64),(nm.T!=0xffffffff).sum(1).cumsum(0)]).int()
    def fwd(nm):
        state["fwd"]+=1
        return codes(nm)
    def reduced(gray,idx,block):
        state["callback"]+=1
        return torch.tensor([0],dtype=torch.int32),torch.tensor([0,1],dtype=torch.int32)
    kernels.cuda=types.SimpleNamespace(hashmap_build_submanifold_conv_neighbour_map=map_,
        neighbor_map_post_process_for_masked_implicit_gemm_1=bwd,
        neighbor_map_post_process_for_masked_implicit_gemm_1_no_bwd=fwd,
        neighbor_map_post_process_for_masked_implicit_gemm_2=reduced)
    def conv(feats,w,bias,neighbor,idx,cb,seg):
        cb(32);seg(32)
        mask=neighbor!=0xffffffff
        tmp=torch.zeros(len(neighbor),neighbor.shape[1],feats.shape[1],dtype=feats.dtype)
        tmp[mask]=feats[neighbor[mask].long()]
        out=tmp.flatten(1)@w.flatten(1).T
        if bias is not None:out=out+bias
        return out
    kernels.triton=types.SimpleNamespace(sparse_submanifold_conv_fwd_masked_implicit_gemm=conv,
        sparse_submanifold_conv_fwd_masked_implicit_gemm_splitk=conv)
    name="flex_gemm.ops.spconv.submanifold_conv3d"
    mod=types.ModuleType(name);mod.__package__="flex_gemm.ops.spconv";sys.modules[name]=mod
    exec(compile(src,str(path),"exec"),mod.__dict__)
    C=mod.SubMConv3dFunction
    torch.set_num_threads(4);torch.manual_seed(42)
    cases=0
    for algo in (Algorithm.MASKED_IMPLICIT_GEMM,Algorithm.MASKED_IMPLICIT_GEMM_SPLITK):
        sp.ALGORITHM=algo
        for n in (1,31,128,1024):
            for density in (.1,.5,1.):
                for dtype in (torch.float32,torch.float16,torch.bfloat16):
                    nm=torch.randint(0,n,(n,27),dtype=torch.int64)
                    nm[torch.rand(n,27)>density]=0xffffffff
                    coords=torch.zeros(n,4,dtype=torch.int32).as_subclass(FakeCudaCoords)
                    feats=torch.randn(n,8,dtype=dtype)
                    weight=torch.nn.Parameter(torch.randn(16,3,3,3,8,dtype=dtype))
                    bias=torch.nn.Parameter(torch.randn(16,dtype=dtype))
                    shape=torch.Size([1,8,n,1,1])
                    with torch.no_grad():
                        stock,c1=mod.sparse_submanifold_conv3d(feats,coords,shape,weight,bias)
                        opt,c2=forward_only(C,feats,coords,shape,weight,bias)
                        assert torch.equal(stock.contiguous().view(torch.uint8),opt.contiguous().view(torch.uint8))
                        for k in ("gray_code","sorted_idx","neighbor_map","valid_kernel_32","valid_kernel_seg_32"):
                            assert torch.equal(getattr(c1,k),getattr(c2,k)),k
                        for k in ("valid_signal_i","valid_signal_o","valid_signal_seg"):
                            assert hasattr(c1,k) and not hasattr(c2,k),k
                        before=state.copy()
                        opt2,c3=forward_only(C,feats,coords,shape,weight,bias,c2)
                        assert c3 is c2 and state==before and torch.equal(opt2,opt)
                    cases+=1
    assert state["bwd"]==state["fwd"]==cases
    print("P11_FORWARD "+json.dumps({"cases":cases,"exact":True,"backward_builds_stock":state["bwd"],"forward_only_builds":state["fwd"],"cache_reuse_passed":True}),flush=True)
if __name__=="__main__":main()
