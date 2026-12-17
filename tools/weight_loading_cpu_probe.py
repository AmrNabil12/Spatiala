"""P13 actual TRELLIS decoder checkpoint validation + bounded parallel comparison.
No GPU; FlexGEMM/mesh imports stubbed solely for model construction.
Downloads public Microsoft checkpoint files only, verifies accepted-run hashes.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import types
import tempfile
import statistics
import torch
from torch import nn
from safetensors.torch import save_file
from weight_loading_cpu_candidate import *

ROOT=Path(__file__).resolve().parents[1]
def package(name,path):
    m=types.ModuleType(name);m.__path__=[str(path)];sys.modules[name]=m;return m

def setup():
    package("trellis2",ROOT/"trellis2");package("trellis2.modules",ROOT/"trellis2/modules")
    fg=package("flex_gemm",ROOT);ops=package("flex_gemm.ops",ROOT);sc=package("flex_gemm.ops.spconv",ROOT)
    fg.ops=ops;ops.spconv=sc
    def unavailable(*a,**kw):raise RuntimeError("native convolution is not part of weight validation")
    sc.sparse_submanifold_conv3d=unavailable
    rep=package("trellis2.representations",ROOT);rep.Mesh=object
    vox=package("o_voxel",ROOT);convert=package("o_voxel.convert",ROOT);convert.flexible_dual_grid_to_mesh=unavailable
    import trellis2.models as models
    return models

FILES={
"shape_dec_next_dc_f16c32_fp16":("e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581",948490494),
"tex_dec_next_dc_f16c32_fp16":("97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c",948458812),
}
def actual_jobs(models):
    from huggingface_hub import hf_hub_download
    jobs=[]
    for name,(expected,size) in FILES.items():
        repo="microsoft/TRELLIS.2-4B"
        config=Path(hf_hub_download(repo,f"ckpts/{name}.json"))
        path=Path(hf_hub_download(repo,f"ckpts/{name}.safetensors"))
        sha=hashlib.file_digest(path.open("rb"),"sha256").hexdigest()
        assert sha==expected and path.stat().st_size==size,(name,sha)
        raw=config.read_bytes()
        config_blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        # Match accepted Global Volume config blobs as well as weights.
        accepted_configs={"6d56778af0737ad21a8a877f79e534f848589f05","f5ec14c7f71b3d7f2cb0221c5f568a6871dc5e90","ab2a8b183fd4fd5213e9898a7f499c7c857b1a86","e17107bef522e2aded7b3bc22ef421b57e16e779","e46164e905de0e68328f5f4b1f128b8dac608d97","f71c87cda44a9a940fa3a2d250a0944d606d2245","6e39aacbf7bd43d16d3dad35c95d43c0b17d6a4f","b260bbc6cce80ccd7b61e32a40474225522b2043","cfd8d761e89aad595e97ec0cfe4b8469c9053583","d949ce887c62645f6a927ee66bba2a0df56e383e","06d8fa9d7f2f4c6f1cf0dc6e7bfd194153176a42","37c8ac58bec2f52dac34204978a7b61b69e3da76","9f3affaf13ab29fe48105229da9fab72ea8de716"}
        assert config_blob in accepted_configs,(name,config_blob)
        cfg=json.loads(raw)
        factory=lambda cfg=cfg: models.__getattr__(cfg["name"])(**cfg["args"])
        jobs.append((factory,path))
        print("P13_FILE "+json.dumps({"name":name,"bytes":size,"sha256":sha,"config_blob":config_blob,"class":cfg["name"]}),flush=True)
    return jobs

def synthetic_jobs(models,root):
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    jobs=[]
    for i in range(4):
        def factory(i=i):
            return SparseUnetVaeDecoder(out_channels=6+i,model_channels=[256,128,64],latent_channels=32,
                num_blocks=[2,3,0],block_type=["SparseConvNeXtBlock3d"]*3,up_block_type=["SparseResBlockC2S3d"]*2,
                block_args=[{}]*3,pred_subdiv=False,use_fp16=True)
        m=factory();p=root/f"{i}.safetensors";save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(p))
        jobs.append((factory,p));del m
    return jobs

def negative_tests(root):
    class Hidden(nn.Module):
        def __init__(self):
            super().__init__();self.p=nn.Parameter(torch.randn(4));self.extra=torch.arange(4.)
    try:prepare(Hidden)
    except Ineligible:pass
    else:raise AssertionError("hidden tensor allowed")
    fac=lambda:nn.Linear(8,4)
    m=fac();state=m.state_dict()
    for mode in ("missing","extra","wrong-shape","wrong-dtype"):
        bad=dict(state)
        if mode=="missing":bad.pop("bias")
        elif mode=="extra":bad["unexpected"]=torch.zeros(1)
        elif mode=="wrong-shape":bad["bias"]=torch.zeros(5)
        else:bad["bias"]=torch.zeros(4,dtype=torch.int32)
        path=root/(mode+".safetensors");save_file(bad,str(path))
        try:materialize(prepare(fac),path)
        except Ineligible:pass
        else:raise AssertionError(mode+" accepted")
    class Tied(nn.Module):
        def __init__(self):
            super().__init__();self.a=nn.Linear(2,2);self.b=self.a
    try:prepare(Tied)
    except Ineligible:pass
    else:raise AssertionError("tied tensor allowed")
    print("P13_NEGATIVE "+json.dumps({"rejected":6}),flush=True)

def evaluate(jobs,actual):
    # Compare full tensor fingerprints after all pages have been read, and compare
    # a seeded real linear layer output as an independent functional smoke test.
    def run(mode,threads):
        torch.set_num_threads(threads);torch.manual_seed(170)
        t=time.perf_counter()
        if mode=="stock":ms=[stock_load(f,p) for f,p in jobs]
        else:
            method,workers=mode.split("-")
            ms=batch_load(jobs,int(workers),method)
        load_s=time.perf_counter()-t
        t=time.perf_counter()
        fp=[fingerprint(m) for m in ms]
        for m in ms:m.eval()
        torch.set_num_threads(4) # fixed functional test thread count across loading modes
        torch.manual_seed(42) # pipeline seeds generation after loading
        outs=[]
        with torch.no_grad():
            for m in ms:
                layer=m.from_latent
                x=torch.randn(7,layer.weight.shape[1],dtype=layer.weight.dtype)
                y=torch.nn.functional.linear(x,layer.weight,layer.bias)
                outs.append(hashlib.sha256(y.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
        verify_s=time.perf_counter()-t
        result={"mode":mode,"threads":threads,"load_s":load_s,"verify_s":verify_s,
            "load_and_verify_s":load_s+verify_s,"fingerprints":fp,"linear_outputs":outs}
        del ms;gc.collect()
        return result
    modes=[("stock",4),("copy-1",4),("copy-2",2),("assign-1",4),("assign-2",2)]
    if not actual:modes += [("copy-4",1),("assign-4",1)]
    ref=None;rows=[]
    for mode,threads in modes:
        times=[]
        for rep in range(2 if actual else 3):
            row=run(mode,threads)
            key=(row["fingerprints"],row["linear_outputs"])
            if ref is None:ref=key
            assert key[0]==ref[0],(mode,"parameter fingerprint mismatch",[(i,x["sha256"],ref[0][i]["sha256"]) for i,x in enumerate(key[0]) if x!=ref[0][i]])
            assert key[1]==ref[1],(mode,"functional output mismatch",key[1],ref[1])
            times.append(row)
        out={"mode":mode,"threads":threads,"models":len(jobs),"exact":True,"tensors":sum(x["tensors"] for x in ref[0]),
            "materialized_bytes":sum(x["bytes"] for x in ref[0]),
            **{k:statistics.median(x[k] for x in times) for k in ("load_s","verify_s","load_and_verify_s")}}
        rows.append(out);print("P13_RESULT "+json.dumps(out),flush=True)
    print("P13_SUMMARY "+json.dumps({"actual":actual,"all_exact":True,"rows":rows,
        "sha256":[x["sha256"] for x in ref[0]]}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--actual",action="store_true");a=p.parse_args()
    torch.set_num_threads(4);models=setup()
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);negative_tests(root)
        jobs=actual_jobs(models) if a.actual else synthetic_jobs(models,root)
        evaluate(jobs,a.actual)
