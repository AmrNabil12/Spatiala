import os,sys,json,time,statistics,shutil,tempfile
from pathlib import Path
import torch
from inference_runtime_probe import setup,fingerprint
import inference_cpu_candidates as cache
from kv_storage_cpu_candidate import patch as storage_patch
from inference_runtime_patch import patch_attention
from attention_storage_cpu_candidate import patch_attention as repack_patch
from norm_storage_candidate import patch as norm_patch
ROOT=Path(__file__).resolve().parents[1]
# Use actual P26 cache accounting in the integration process.
exec(compile(storage_patch((ROOT/"tools/inference_cpu_candidates.py").read_text()),"cache","exec"),cache.__dict__)
from normalized_kv_candidate import patch,packed_normalized,unpack

def main():
    torch.set_num_threads(4);torch.manual_seed(42)
    os.environ.update(SPATIALA_CROSS_KV_CACHE="1",SPATIALA_KV_UNIQUE_STORAGE="1",SPATIALA_RMS_PRIVATE_BUFFER="1")
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"trellis2";shutil.copytree(ROOT/"trellis2",root)
        p=root/"modules/sparse/attention/modules.py";p.write_text(patch(norm_patch(repack_patch(patch_attention(p.read_text())))))
        setup(root)
        from trellis2.modules.sparse.basic import SparseTensor
        from trellis2.modules.sparse.attention import modules
        original=modules.sparse_scaled_dot_product_attention
        calls=[]
        def observe(q,k,v):
            calls.append(tuple(fingerprint(t.feats if hasattr(t,"feats") else t) for t in (q,k,v)))
            return original(q,k,v)
        modules.sparse_scaled_dot_product_attention=observe
        cases=0
        with torch.no_grad():
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                for batch in (1,2):
                    for tokens in (1,7,257):
                        for budget in (0,8*1024**2):
                            n=5;coords=torch.zeros(batch*n,4,dtype=torch.int32)
                            coords[:,0]=torch.arange(batch).repeat_interleave(n);coords[:,1]=torch.arange(n).repeat(batch)
                            x=SparseTensor(torch.randn(batch*n,32,dtype=dtype),coords,torch.Size([batch,32]))
                            ctx=torch.randn(batch,tokens,24,dtype=dtype)
                            a=modules.SparseMultiHeadAttention(32,4,type="cross",ctx_channels=24,qk_rms_norm=True).to(dtype).eval()
                            refs=[]
                            for mode in ("stock","candidate"):
                                os.environ["SPATIALA_NORMALIZED_KV_CACHE"]=str(int(mode=="candidate"))
                                before=len(calls)
                                with cache.sampling_cache(budget) as stats:
                                    results=[fingerprint(a(x,ctx).feats) for _ in range(3)]
                                    assert stats["bytes"]<=budget
                                    if budget:assert stats["hits"]==2 and stats["misses"]==1
                                    else:assert not stats["entries"]
                                    refs.append((results,calls[before:],stats["bytes"]))
                                assert not stats["entries"]
                            assert refs[0]==refs[1],(dtype,batch,tokens,budget,refs)
                            cases+=1
            print("P39_EXACT "+json.dumps({"cases":cases,"attention_inputs_exact_including_strides":True,"cache_bytes_unchanged":True}),flush=True)
            a=modules.SparseMultiHeadAttention(1536,12,type="cross",ctx_channels=1024,qk_rms_norm=True).to(torch.bfloat16).eval()
            ctx=torch.randn(1,1024,1024,dtype=torch.bfloat16)
            with cache.sampling_cache(128*1024**2) as stats:
                first=packed_normalized(a,ctx)
                assert first is packed_normalized(a,ctx)
                ctx.add_(1)
                second=packed_normalized(a,ctx)
                assert first is not second
                a.k_rms_norm.gamma.add_(1)
                third=packed_normalized(a,ctx)
                assert third is not second
                assert stats["hits"]==1 and stats["misses"]==3
            # Isolate repeated K processing after a cached projection.
            raw=a._fused_pre(a.to_kv(ctx),num_fused=2);k,v=raw.unbind(-3)
            packed=raw.clone();pk,pv=packed.unbind(-3);pk.copy_(a.k_rms_norm(k))
            assert fingerprint(a.k_rms_norm(k))==fingerprint(unpack(packed)[0])
            rows=[]
            for mode in ("stock","candidate","candidate","stock"):
                times=[]
                for _ in range(7):
                    t=time.perf_counter()
                    out=a.k_rms_norm(k) if mode=="stock" else unpack(packed)[0]
                    times.append(time.perf_counter()-t);del out
                rows.append((mode,statistics.median(times)))
            print("P39_BENCH "+json.dumps({"context_tokens":1024,"channels":1536,"stock_s":statistics.median(v for k,v in rows if k=="stock"),"candidate_s":statistics.median(v for k,v in rows if k=="candidate"),"extra_cache_bytes":0}),flush=True)
if __name__=="__main__":main()
