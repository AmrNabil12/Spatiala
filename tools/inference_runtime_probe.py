"""Integration comparison of actual TRELLIS Python interfaces.
CPU convolution/attention substitutes are used identically in both processes.
No native CUDA equivalence or performance claim is made.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
FLAGS=("SPATIALA_C2S_INDEX_REUSE","SPATIALA_SPARSE_BATCH_BROADCAST","SPATIALA_CROSS_KV_CACHE","SPATIALA_FINAL_EULER_ONLY")

def package(name,path):
    m=types.ModuleType(name);m.__path__=[str(path)];sys.modules[name]=m
    return m

def setup(root):
    for name,rel in [("trellis2",""),("trellis2.modules","modules"),("trellis2.pipelines","pipelines")]:
        package(name,root/rel)
    fg=package("flex_gemm",root);ops=package("flex_gemm.ops",root);sc=types.ModuleType("flex_gemm.ops.spconv")
    fg.ops=ops;ops.spconv=sc
    sc.set_algorithm=lambda *a:None;sc.set_hashmap_ratio=lambda *a:None
    def conv(feats,coords,shape,weight,bias,cache,dilation):
        w=weight[:,weight.shape[1]//2,weight.shape[2]//2,weight.shape[3]//2,:]
        return F.linear(feats,w,bias), object() if cache is None else cache
    sc.sparse_submanifold_conv3d=conv
    sys.modules["flex_gemm.ops.spconv"]=sc
    fa=types.ModuleType("flash_attn")
    def attn(q,k,v,cq,ck,*a,**kw):
        out=[]
        for i in range(cq.numel()-1):
            qs=q[int(cq[i]):int(cq[i+1])].transpose(0,1)
            ks=k[int(ck[i]):int(ck[i+1])].transpose(0,1)
            vs=v[int(ck[i]):int(ck[i+1])].transpose(0,1)
            out.append(F.scaled_dot_product_attention(qs,ks,vs).transpose(0,1))
        return torch.cat(out,0)
    def qkv(t,c,*a,**kw):
        q,k,v=t.unbind(1);return attn(q,k,v,c,c)
    def kv(q,t,cq,ck,*a,**kw):
        k,v=t.unbind(1);return attn(q,k,v,cq,ck)
    fa.flash_attn_varlen_func=attn;fa.flash_attn_varlen_qkvpacked_func=qkv;fa.flash_attn_varlen_kvpacked_func=kv
    sys.modules["flash_attn"]=fa

def fingerprint(t):
    return {"shape":list(t.shape),"stride":list(t.stride()),"dtype":str(t.dtype),
            "hash":hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}

def child(root):
    sys.path.insert(0,str(ROOT/"runpod"))
    setup(root)
    from trellis2.modules.sparse.basic import SparseTensor
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseResBlockC2S3d
    from trellis2.modules.sparse.attention.modules import SparseMultiHeadAttention
    from trellis2.pipelines.samplers.flow_euler import FlowEulerGuidanceIntervalSampler
    import inference_cpu_candidates as candidates
    torch.set_num_threads(4);torch.manual_seed(42)
    outputs={};count=[0]
    original=candidates.subdivision_plan
    def counted(*a):
        count[0]+=1;return original(*a)
    candidates.subdivision_plan=counted
    with torch.no_grad():
        coords=torch.stack([torch.zeros(128,dtype=torch.int32),torch.arange(128,dtype=torch.int32),
                            torch.zeros(128,dtype=torch.int32),torch.zeros(128,dtype=torch.int32)],1)
        feats=torch.randn(128,16);x=SparseTensor(feats,coords,torch.Size([1,16]))
        sub=SparseTensor(torch.randn(128,8),coords,torch.Size([1,8]))
        block=SparseResBlockC2S3d(16,8,pred_subdiv=False).eval()
        y=block(x,sub)
        outputs["decoder"]=[fingerprint(y.feats),fingerprint(y.coords)]
        # Real sparse elementwise API, not direct comparison to a synthetic op.
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            z=x.replace(feats.to(dtype));scale=torch.randn(1,16).to(dtype);shift=torch.randn(1,16).to(dtype)
            outputs["mod-"+str(dtype)]=fingerprint((z*(1+scale)+shift).feats)
        for norm in (False,True):
            a=SparseMultiHeadAttention(16,4,type="cross",ctx_channels=12,qk_rms_norm=norm).eval()
            pos=torch.randn(1,19,12);neg=torch.zeros_like(pos)
            with candidates.sampling_cache() as stats:
                for k in range(4):
                    for tag,cond in [("pos",pos),("neg",neg)]:
                        out=a(x.replace(feats+k*.1),cond)
                        outputs[f"attn-{norm}-{k}-{tag}"]=fingerprint(out.feats)
                if os.getenv("SPATIALA_CROSS_KV_CACHE")=="1":
                    assert stats["hits"]==6 and stats["misses"]==2
        sampler=FlowEulerGuidanceIntervalSampler(.001)
        for sparse in (False,True):
            for conflict in (False,True):
                if not sparse and conflict:continue
                for history in (False,True):
                    torch.manual_seed(170)
                    noise=x.replace(feats.clone()) if sparse else torch.randn(1,128,16)
                    if sparse: noise.clear_spatial_cache()
                    def model(v,t,cond,**kw):
                        if sparse:
                            result=v.replace(v.feats*.2+cond+torch.randn_like(v.feats)*.001)
                            if conflict:
                                # Deliberately distinct cache with conflicting data.
                                v.register_spatial_cache("probe",1)
                                result._spatial_cache={}
                                result.register_spatial_cache("probe",2)
                            return result
                        return v*.2+cond+torch.randn_like(v)*.001
                    result=sampler.sample(model,noise,cond=.1,neg_cond=-.1,steps=12,rescale_t=3.0,
                        guidance_strength=7.5,guidance_rescale=.5,guidance_interval=(.6,1.0),verbose=False,retain_history=history)
                    out=result.samples
                    key=f"sampler-{sparse}-{conflict}-{history}"
                    outputs[key]={"sample":fingerprint(out.feats if sparse else out),
                        "history":[len(result.pred_x_t),len(result.pred_x_0)],
                        "rng":fingerprint(torch.random.get_rng_state())}
                    if sparse and conflict:outputs[key]["cache"]=out.get_spatial_cache("probe")
                    if history:
                        outputs[key]["history_hashes"]=[fingerprint(v.feats if sparse else v) for v in result.pred_x_t+result.pred_x_0]
        if os.getenv("SPATIALA_C2S_INDEX_REUSE")=="1":assert count[0]==1,count
    print("P5_RUNTIME "+json.dumps({"outputs":outputs,"mapping_calls":count[0]},sort_keys=True),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--child",type=Path);a=p.parse_args()
    if a.child:return child(a.child)
    sys.path.insert(0,str(ROOT/"runpod"))
    from memory_only import patched_performance_sampler,patched_decoder
    from inference_runtime_patch import apply
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);stock=d/"stock";candidate=d/"candidate"
        shutil.copytree(ROOT/"trellis2",stock)
        decoder=stock/"models/sc_vaes/sparse_unet_vae.py";decoder.write_text(patched_decoder(decoder.read_text()))
        sampler=stock/"pipelines/samplers/flow_euler.py";sampler.write_text(patched_performance_sampler(sampler.read_text()))
        shutil.copytree(stock,candidate);apply(candidate)
        results={}
        for mode,path,enabled in [("stock",stock,False),("disabled",candidate,False),("enabled",candidate,True)]:
            env=dict(os.environ,SPARSE_CONV_BACKEND="flex_gemm",SPARSE_ATTN_BACKEND="flash_attn")
            env.update({k:str(int(enabled)) for k in FLAGS})
            cp=subprocess.run([sys.executable,__file__,"--child",str(path)],env=env,capture_output=True,text=True)
            print(cp.stderr,flush=True);cp.check_returncode()
            data=json.loads(next(l[len("P5_RUNTIME "):] for l in cp.stdout.splitlines() if l.startswith("P5_RUNTIME ")))
            results[mode]=data
            print("P5_MODE "+json.dumps({"mode":mode,"checks":len(data["outputs"]),"mapping_calls":data["mapping_calls"]}),flush=True)
        for mode in ("disabled","enabled"):
            for k,v in results["stock"]["outputs"].items():
                assert v==results[mode]["outputs"][k],(mode,k,v,results[mode]["outputs"][k])
        print("P5_INTEGRATION "+json.dumps({"exact":True,"checks":len(results["stock"]["outputs"]),"modes":list(results)}),flush=True)
if __name__=="__main__":main()
