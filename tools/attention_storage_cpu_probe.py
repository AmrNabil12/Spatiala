"""Test actual TRELLIS attention code with identical CPU SDPA substitutes.
Large allocation benchmark tests packing only, not native attention speed.
"""
import json
import os
from pathlib import Path
import statistics
import tempfile
import shutil
import sys
import time
import torch
from inference_runtime_probe import setup,fingerprint
from inference_cpu_candidates import sampling_cache
from attention_storage_cpu_candidate import *

ROOT=Path(__file__).resolve().parents[1]

def bench():
    torch.set_num_threads(4)
    class T:
        def __init__(self,feats):self.feats=feats
        def replace(self,x):return T(x)
    torch.manual_seed(42)
    for n in (8192,42601):
        for dtype in (torch.float16,torch.bfloat16):
            p=torch.randn(n,3,12,128,dtype=dtype)
            q=torch.randn(n,12,128,dtype=dtype);k=torch.randn_like(q)
            packed=T(p)
            v=T(p[:,2]);q,k=T(q),T(k)
            with torch.no_grad():
                ref=torch.stack([q.feats,k.feats,v.feats],1)
                out=repack(packed,q,k,v)
                assert out is packed and torch.equal(out.feats.view(torch.uint8),ref.view(torch.uint8))
                del ref
                def measure(fn):
                    times=[]
                    for _ in range(5):
                        t=time.perf_counter();o=fn();times.append(time.perf_counter()-t);del o
                    return statistics.median(times)
                a=measure(lambda:torch.stack([q.feats,k.feats,v.feats],1))
                b=measure(lambda:repack(packed,q,k,v))
            print("P15_PACK "+json.dumps({"tokens":n,"dtype":str(dtype),"stock_s":a,"candidate_s":b,
                   "avoided_bytes":p.numel()*p.element_size(),"exact":True}),flush=True)

def integration(root):
    setup(root)
    from trellis2.modules.sparse.basic import SparseTensor
    from trellis2.modules.sparse.attention.modules import SparseMultiHeadAttention
    torch.set_num_threads(4);torch.manual_seed(170)
    checks=0;hits=0
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        for rope in (False,True):
            for norm in (False,True):
                for batch in (1,2):
                    for kind in ("self","cross"):
                        if kind=="cross" and rope:continue
                        n=12
                        coords=torch.zeros(batch*n,4,dtype=torch.int32)
                        coords[:,0]=torch.arange(batch).repeat_interleave(n)
                        coords[:,1]=torch.arange(n).repeat(batch)
                        feats=torch.randn(batch*n,32).to(dtype)
                        x=SparseTensor(feats,coords,torch.Size([batch,32]))
                        a=SparseMultiHeadAttention(32,4,type=kind,ctx_channels=24,use_rope=rope,qk_rms_norm=norm).to(dtype).eval()
                        cond=torch.randn(batch,7,24).to(dtype)
                        os.environ.update(SPATIALA_REUSE_QKV_STORAGE="0",SPATIALA_FLASH_METADATA_REUSE="0")
                        with torch.no_grad():
                            ref=a(x,None if kind=="self" else cond)
                            os.environ.update(SPATIALA_REUSE_QKV_STORAGE="1",SPATIALA_FLASH_METADATA_REUSE="1")
                            with sampling_cache() as stats:
                                for _ in range(3):
                                    y=a(x,None if kind=="self" else cond)
                                    assert fingerprint(ref.feats)==fingerprint(y.feats)
                                    assert torch.equal(ref.coords,y.coords)
                                hits+=stats["hits"]
                        checks+=1
    # Explicitly test metadata cache separation by layout and cleanup.
    with torch.no_grad(),sampling_cache() as stats:
        x=flash_offsets([1,4],torch.device("cpu"))
        assert x is flash_offsets([1,4],torch.device("cpu"))
        y=flash_offsets([4,1],torch.device("cpu"))
        assert torch.equal(x,torch.tensor([0,1,5],dtype=torch.int32))
        assert torch.equal(y,torch.tensor([0,4,5],dtype=torch.int32))
        assert stats["hits"]==1
    assert not stats["entries"]
    print("P15_INTEGRATION "+json.dumps({"cases":checks,"metadata_hits":hits,"exact":True}),flush=True)

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"trellis2";shutil.copytree(ROOT/"trellis2",root)
        p=root/"modules/sparse/attention/modules.py";p.write_text(patch_attention(p.read_text()))
        p=root/"modules/sparse/attention/full_attn.py";p.write_text(patch_metadata(p.read_text()))
        integration(root)
    bench()
