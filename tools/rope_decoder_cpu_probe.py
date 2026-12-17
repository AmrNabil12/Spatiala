import json,os,shutil,sys,tempfile,time,statistics
from pathlib import Path
import torch
from torch.nn import functional as F
from inference_runtime_probe import setup,fingerprint
from rope_private_candidate import patch as rope_patch,rotate
from decoder_activation_candidate import patch as decoder_patch,mlp_private
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runpod"))
from memory_only import patched_decoder
from inference_runtime_patch import patch_decoder,patch_spatial,patch_attention
from terminal_coords_cpu_candidate import patch as terminal_patch
from residual_cpu_candidate import patch as residual_patch
from compact_gather_candidate import patch as gather_patch
from attention_storage_cpu_candidate import patch_attention as repack_patch
from norm_storage_candidate import patch as norm_patch

def measure(fn):
    a=[]
    for _ in range(5):
        t=time.perf_counter();out=fn();a.append(time.perf_counter()-t);del out
    return statistics.median(a)

def main():
    torch.set_num_threads(4);torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"trellis2";shutil.copytree(ROOT/"trellis2",root)
        p=root/"modules/sparse/attention/rope.py";p.write_text(rope_patch(p.read_text()))
        p=root/"modules/sparse/attention/modules.py";p.write_text(norm_patch(repack_patch(patch_attention(p.read_text()))))
        p=root/"modules/sparse/spatial/spatial2channel.py";p.write_text(gather_patch(patch_spatial(p.read_text())))
        p=root/"models/sc_vaes/sparse_unet_vae.py";p.write_text(decoder_patch(residual_patch(terminal_patch(patch_decoder(patched_decoder(p.read_text()))))))
        setup(root)
        from trellis2.modules.sparse.basic import SparseTensor
        from trellis2.modules.sparse.attention.modules import SparseMultiHeadAttention
        from trellis2.models.sc_vaes.sparse_unet_vae import SparseConvNeXtBlock3d,SparseResBlockC2S3d
        os.environ.update(SPATIALA_REUSE_QKV_STORAGE="1",SPATIALA_RMS_PRIVATE_BUFFER="1",
                          SPATIALA_C2S_INDEX_REUSE="1",SPATIALA_DEFER_RESIDUAL="1",SPATIALA_C2S_COMPACT_GATHER="1")
        count=0
        with torch.no_grad():
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                for batch in (1,2):
                    for heads,dim in ((4,8),(4,24),(12,128)):
                        for norm in (False,True):
                            n=13;coords=torch.zeros(batch*n,4,dtype=torch.int32)
                            coords[:,0]=torch.arange(batch).repeat_interleave(n)
                            coords[:,1]=torch.arange(n).repeat(batch)
                            x=SparseTensor(torch.randn(batch*n,heads*dim,dtype=dtype),coords,torch.Size([batch,heads*dim]))
                            initial=fingerprint(x.feats)
                            layer=SparseMultiHeadAttention(heads*dim,heads,use_rope=True,qk_rms_norm=norm).to(dtype).eval()
                            os.environ["SPATIALA_ROPE_PRIVATE_BUFFER"]="0";a=layer(x)
                            os.environ["SPATIALA_ROPE_PRIVATE_BUFFER"]="1";b=layer(x)
                            assert fingerprint(a.feats)==fingerprint(b.feats) and fingerprint(x.feats)==initial
                            assert torch.equal(a.coords,b.coords);count+=1
            print("P35_ATTN "+json.dumps({"cases":count,"exact":True}),flush=True)
            count=0
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                for n in (7,128,2048):
                    for ch in (16,64,128):
                        coords=torch.zeros(n,4,dtype=torch.int32);coords[:,1]=torch.arange(n)
                        feat=torch.randn(n,ch,dtype=dtype);mask=torch.rand(n,8)>.5;mask[:,0]=True
                        for layer in (SparseConvNeXtBlock3d(ch),SparseResBlockC2S3d(ch,ch//2,pred_subdiv=False)):
                            layer=layer.to(dtype).eval()
                            for mod in layer.modules():
                                if isinstance(mod,torch.nn.LayerNorm):mod.float()
                            if isinstance(layer,SparseConvNeXtBlock3d):layer.mlp[2].weight.normal_(0,.01)
                            else:layer.conv2.weight.normal_(0,.01)
                            def run():
                                x=SparseTensor(feat.clone(),coords.clone(),torch.Size([1,ch]))
                                if isinstance(layer,SparseConvNeXtBlock3d):return layer(x)
                                return layer(x,x.replace(mask.to(dtype)*2-1))
                            os.environ["SPATIALA_DECODER_PRIVATE_SILU"]="0";a=run()
                            os.environ["SPATIALA_DECODER_PRIVATE_SILU"]="1";b=run()
                            assert fingerprint(a.feats)==fingerprint(b.feats) and fingerprint(a.coords)==fingerprint(b.coords)
                            assert a._spatial_cache.keys()==b._spatial_cache.keys();count+=1
            print("P36_DECODER "+json.dumps({"cases":count,"exact":True}),flush=True)
            # Verify hook-observable modules fall back to original sequential.
            mlp=torch.nn.Sequential(torch.nn.Linear(8,16),torch.nn.SiLU(),torch.nn.Linear(16,8)).eval()
            seen=[];hook=mlp[1].register_forward_hook(lambda *a:seen.append(1))
            x=torch.randn(2,8);assert torch.equal(mlp(x),mlp_private(mlp,x)) and len(seen)==2;hook.remove()
            for n in (8192,42601):
                q=torch.randn(n,12,128,dtype=torch.bfloat16)
                phase=torch.polar(torch.ones(n,64),torch.randn(n,64))
                def stock():
                    a=torch.view_as_complex(q.float().reshape(n,12,64,2))
                    return torch.view_as_real(a*phase.unsqueeze(-2)).reshape(n,12,128).to(q.dtype)
                def cand():return rotate(q,phase)
                assert fingerprint(stock())==fingerprint(cand())
                print("P35_BENCH "+json.dumps({"tokens":n,"stock_s":measure(stock),"candidate_s":measure(cand),"avoided_bytes":q.numel()*4}),flush=True)
            for n in (100000,500000):
                x=torch.randn(n,128,dtype=torch.float16)
                # Equal fresh input allocations; only the activation allocation differs.
                def stock():return F.silu(x.clone())
                def cand():return F.silu(x.clone(),inplace=True)
                assert torch.equal(stock(),cand())
                print("P36_BENCH "+json.dumps({"rows":n,"stock_s":measure(stock),"candidate_s":measure(cand),"avoided_bytes":x.numel()*2}),flush=True)
if __name__=="__main__":main()
