import os,sys,torch,json,shutil,tempfile,time,statistics
from pathlib import Path
import torch.nn.functional as F
from inference_runtime_probe import setup,fingerprint
from inference_runtime_patch import patch_attention
from attention_storage_cpu_candidate import patch_attention as storage_patch
from norm_storage_candidate import patch,normalize
ROOT=Path(__file__).resolve().parents[1]
def main():
    torch.set_num_threads(4);torch.manual_seed(170)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"trellis2";shutil.copytree(ROOT/"trellis2",root)
        p=root/"modules/sparse/attention/modules.py";p.write_text(patch(storage_patch(patch_attention(p.read_text()))))
        setup(root)
        from trellis2.modules.sparse.basic import SparseTensor
        from trellis2.modules.sparse.attention.modules import SparseMultiHeadAttention
        checks=0
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for batch in (1,2):
                for rope in (False,True):
                    for kind in ("self","cross"):
                        if kind=="cross" and rope:continue
                        for c,h in ((32,4),(96,4)):
                            n=13;coord=torch.zeros(batch*n,4,dtype=torch.int32)
                            coord[:,0]=torch.arange(batch).repeat_interleave(n)
                            coord[:,1]=torch.arange(n).repeat(batch)
                            feats=torch.randn(batch*n,c).to(dtype)
                            x=SparseTensor(feats,coord,torch.Size([batch,c]))
                            a=SparseMultiHeadAttention(c,h,type=kind,ctx_channels=24,use_rope=rope,qk_rms_norm=True).to(dtype).eval()
                            cond=torch.randn(batch,7,24).to(dtype)
                            os.environ.update(SPATIALA_REUSE_QKV_STORAGE="1",SPATIALA_RMS_PRIVATE_BUFFER="0")
                            with torch.no_grad():
                                ref=a(x,None if kind=="self" else cond)
                                os.environ["SPATIALA_RMS_PRIVATE_BUFFER"]="1"
                                y=a(x,None if kind=="self" else cond)
                            assert fingerprint(ref.feats)==fingerprint(y.feats)
                            assert torch.equal(ref.coords,y.coords) and torch.equal(x.feats,feats)
                            checks+=1
        # Direct mixed precision normalization is NOT assumed equivalent.
        mismatches=[]
        for dtype in (torch.float16,torch.bfloat16):
            for c in (64,512,1536):
                x=torch.randn(2048,c,dtype=dtype);w=torch.randn(c);b=torch.randn(c)
                for affine in (False,True):
                    a=F.layer_norm(x.float(),(c,),w if affine else None,b if affine else None,1e-6).to(dtype)
                    z=F.layer_norm(x,(c,),w if affine else None,b if affine else None,1e-6)
                    mismatches.append(int((a!=z).sum()))
        print("P27_EXACT "+json.dumps({"attention_cases":checks,"direct_layernorm_mismatches":mismatches}),flush=True)
        for n in (8192,42601):
            x=torch.randn(n,12,128);g=torch.randn(12,128)
            def stock():return F.normalize(x,dim=-1)*g*(128**.5)
            def cand():return normalize(x,g,128**.5)
            with torch.no_grad():
                assert torch.equal(stock(),cand())
                rows=[]
                for mode in ("stock","candidate","candidate","stock"):
                    fn=stock if mode=="stock" else cand
                    times=[]
                    for _ in range(3):
                        t=time.perf_counter();o=fn();times.append(time.perf_counter()-t);del o
                    rows.append((mode,statistics.median(times)))
            print("P27_NORM "+json.dumps({"tokens":n,"stock_s":statistics.median(v for k,v in rows if k=="stock"),"candidate_s":statistics.median(v for k,v in rows if k=="candidate"),"avoided_intermediate_bytes":2*x.numel()*x.element_size()}),flush=True)
if __name__=="__main__":main()
