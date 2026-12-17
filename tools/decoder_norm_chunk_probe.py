import json,os,statistics,sys,time
from pathlib import Path
import torch
from inference_runtime_probe import setup,fingerprint
from decoder_norm_chunk_candidate import chunked,patch
from decoder_activation_candidate import patch as activation_patch
from residual_cpu_candidate import patch as residual_patch
from terminal_coords_cpu_candidate import patch as terminal_patch
from inference_runtime_patch import patch_decoder
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runpod"))
from memory_only import patched_decoder
def main():
    torch.set_num_threads(4);torch.manual_seed(42);setup(ROOT/"trellis2")
    from trellis2.modules.norm import LayerNorm32
    s=(ROOT/"trellis2/models/sc_vaes/sparse_unet_vae.py").read_text()
    patch(activation_patch(residual_patch(terminal_patch(patch_decoder(patched_decoder(s))))))
    cases=0
    with torch.no_grad():
        for dtype in (torch.float16,torch.bfloat16):
            for n in (7,1033,65539):
                for c in (32,64,128,512):
                    for affine in (False,True):
                        norm=LayerNorm32(c,elementwise_affine=affine,eps=1e-6).eval()
                        if affine:norm.weight.normal_();norm.bias.normal_()
                        x=torch.randn(n,c,dtype=dtype);before=fingerprint(x)
                        a=norm(x);b=chunked(norm,x,rows=1024)
                        assert fingerprint(a)==fingerprint(b) and fingerprint(x)==before
                        cases+=1
        print("P37_EXACT "+json.dumps({"cases":cases,"exact":True}),flush=True)
        for n,c in ((500000,64),(500000,128),(1000000,64)):
            x=torch.randn(n,c,dtype=torch.float16)
            norm=LayerNorm32(c,elementwise_affine=True,eps=1e-6).eval()
            rows=[]
            for size in (0,16384,65536,262144,262144,65536,16384,0):
                times=[]
                for i in range(3):
                    t=time.perf_counter();o=norm(x) if size==0 else chunked(norm,x,size)
                    times.append(time.perf_counter()-t);del o
                rows.append((size,statistics.median(times)))
            print("P37_NORM "+json.dumps({"rows":n,"channels":c,"timing_s":{str(k):statistics.median(v for s,v in rows if s==k) for k in (0,16384,65536,262144)},"full_fp32_bytes":n*c*8,"bounded_fp32_bytes":65536*c*8}),flush=True)
if __name__=="__main__":main()
