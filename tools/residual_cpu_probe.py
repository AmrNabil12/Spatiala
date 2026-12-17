import os,sys,tempfile,shutil,time,statistics,json
from pathlib import Path
import torch
from inference_runtime_probe import setup,fingerprint
from residual_cpu_candidate import patch,residual_add
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runpod"))
from memory_only import patched_decoder
from inference_runtime_patch import apply
from terminal_coords_cpu_candidate import patch as terminal_patch
def main():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"trellis2";shutil.copytree(ROOT/"trellis2",root)
        p=root/"models/sc_vaes/sparse_unet_vae.py";p.write_text(patched_decoder(p.read_text()))
        from inference_runtime_patch import patch_decoder,patch_spatial
        p.write_text(patch(terminal_patch(patch_decoder(p.read_text()))))
        p=root/"modules/sparse/spatial/spatial2channel.py";p.write_text(patch_spatial(p.read_text()))
        setup(root)
        from trellis2.modules.sparse.basic import SparseTensor
        from trellis2.models.sc_vaes.sparse_unet_vae import SparseResBlockC2S3d
        import residual_cpu_candidate as candidate
        torch.set_num_threads(4);torch.manual_seed(42)
        os.environ["SPATIALA_C2S_INDEX_REUSE"]="1"
        count=[0]
        original=candidate.residual_add
        def counted(*a):count[0]+=1;return original(*a)
        candidate.residual_add=counted
        cases=0
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for n in (7,128,4096):
                for c,out in ((16,8),(64,32),(128,64)):
                    for cached in (False,True):
                        coord=torch.zeros(n,4,dtype=torch.int32);coord[:,1]=torch.arange(n)
                        feat=torch.randn(n,c,dtype=dtype);mask=torch.rand(n,8)>.5;mask[:,0]=True
                        block=SparseResBlockC2S3d(c,out,pred_subdiv=False).to(dtype).eval()
                        block.norm1.float();block.norm2.float()
                        with torch.no_grad():block.conv2.weight.normal_(0,.01)
                        def inp():
                            x=SparseTensor(feat.clone(),coord.clone(),torch.Size([1,c]))
                            sub=SparseTensor(mask.to(dtype)*2-1,x.coords,torch.Size([1,8]))
                            if cached:
                                from inference_cpu_candidates import subdivision_plan
                                x.register_spatial_cache("channel2spatial_2",subdivision_plan(x.coords,mask,2))
                            return x,sub
                        with torch.no_grad():
                            os.environ["SPATIALA_DEFER_RESIDUAL"]="0";a=block(*inp())
                            os.environ["SPATIALA_DEFER_RESIDUAL"]="1";before=count[0];b=block(*inp())
                        assert fingerprint(a.feats)==fingerprint(b.feats) and fingerprint(a.coords)==fingerprint(b.coords)
                        assert count[0]-before==int(not cached),(cached,count)
                        assert a._spatial_cache.keys()==b._spatial_cache.keys()
                        cases+=1
        print("P24_EXACT "+json.dumps({"cases":cases,"fast_path":count[0]}),flush=True)
        n=500000;coords=torch.zeros(n,4,dtype=torch.int32);coords[:,1]=torch.arange(n)
        h=SparseTensor(torch.randn(n,64,dtype=torch.float16),coords,torch.Size([1,64]))
        x=SparseTensor(torch.randn(n,16,dtype=torch.float16),coords,torch.Size([1,16]))
        block=SparseResBlockC2S3d(128,64,pred_subdiv=False).eval()
        with torch.no_grad():
            a=h+block.skip_connection(x);b=residual_add(block,h,x);assert torch.equal(a.feats,b.feats)
            del a,b
            def measure(fn):
                times=[]
                for i in range(7):
                    t=time.perf_counter();o=fn();times.append(time.perf_counter()-t);del o
                return statistics.median(times)
            a=measure(lambda:h+block.skip_connection(x))
            b=measure(lambda:residual_add(block,h,x))
        print("P24_ADD "+json.dumps({"stock_s":a,"candidate_s":b,"avoided_bytes":h.feats.numel()*2}),flush=True)
if __name__=="__main__":main()
