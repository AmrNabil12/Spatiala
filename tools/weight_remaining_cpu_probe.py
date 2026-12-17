"""P16: validate all five remaining public TRELLIS inference checkpoints.
Independent CPU jobs, no remote code execution, no GPU, no deployment.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
import torch
from safetensors.torch import load_file
from weight_loading_cpu_candidate import prepare,materialize,stock_load,tensor_signature,Ineligible
from weight_flow_cpu_probe import prepare_flow,full_fingerprint
from inference_runtime_probe import setup

ROOT=Path(__file__).resolve().parents[1]
NAMES=("slat_flow_img2shape_dit_1_3B_512_bf16","slat_flow_imgshape2tex_dit_1_3B_512_bf16",
       "slat_flow_imgshape2tex_dit_1_3B_1024_bf16","ss_flow_img_dit_1_3B_64_bf16","ss_dec_conv3d_16l8_fp16")
ACCEPTED={
 "ca01377c485bec418076d38ee80166d32dc776d744f2553b835cba1e97a7abf6":2584426920,
 "ec5e0917ef9b7e25ad51dffc7d19687a42019871f94239f2fa7f86264c55b70f":2584574424,
 "580401269059a339b8318ab9ced459a13ba63391721c83a6c383198c29e77686":2584672728,
 "8371aa1c5d13be79dcd5ddfd2cf3835e902e204dc34427169a1c702828e1a94d":2584672728,
 "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a":147591972,
}
CONFIGS={"ab2a8b183fd4fd5213e9898a7f499c7c857b1a86","e46164e905de0e68328f5f4b1f128b8dac608d97",
 "e17107bef522e2aded7b3bc22ef421b57e16e779","6e39aacbf7bd43d16d3dad35c95d43c0b17d6a4f",
 "b260bbc6cce80ccd7b61e32a40474225522b2043","cfd8d761e89aad595e97ec0cfe4b8469c9053583",
 "d949ce887c62645f6a927ee66bba2a0df56e383e","f71c87cda44a9a940fa3a2d250a0944d606d2245","9f3affaf13ab29fe48105229da9fab72ea8de716"}

def load_dense(factory,path,method):
    from trellis2.modules.attention.rope import RotaryPositionEmbedder
    model=prepare(factory)
    state=load_file(str(path),device="cpu")
    target=model.state_dict()
    missing=set(target)-set(state)
    extra=set(state)-set(target)
    if extra or missing-{"rope_phases"}:raise Ineligible("unexpected dense keys "+str((missing,extra)))
    if missing:
        # Exact original CPU constructor operation; no checkpoint tensor overwritten.
        with torch.device("cpu"):
            rope=RotaryPositionEmbedder(model.model_channels//model.num_heads,3)
            coords=torch.meshgrid(*[torch.arange(model.resolution) for _ in range(3)],indexing="ij")
            state["rope_phases"]=rope(torch.stack(coords,dim=-1).reshape(-1,3))
        assert tensor_signature(state["rope_phases"])==tensor_signature(target["rope_phases"])
    for key,t in target.items():
        s=state[key]
        if s.shape!=t.shape or s.layout!=t.layout:raise Ineligible(key)
        if s.dtype!=t.dtype and not (s.is_floating_point() and t.is_floating_point()):
            raise Ineligible("unsafe dtype "+key)
    if method=="copy":
        model.to_empty(device="cpu")
        model.load_state_dict(state,strict=True)
    elif method=="assign":
        for key,t in target.items():
            s=state[key]
            if s.dtype!=t.dtype or s.stride()!=t.stride():
                dest=torch.empty_strided(t.shape,t.stride(),dtype=t.dtype,device="cpu")
                dest.copy_(s);state[key]=dest
        model.load_state_dict(state,strict=True,assign=True)
    else:raise ValueError(method)
    for k,t in model.state_dict().items():
        assert t.device.type=="cpu" and tensor_signature(t)==tensor_signature(target[k]),k
    return model,sorted(missing)

def smoke(model,kind):
    torch.manual_seed(42)
    with torch.no_grad():
        if kind=="SLatFlowModel":
            from trellis2.modules.sparse.basic import SparseTensor
            coords=torch.tensor([[0,1,2,3],[0,2,2,3],[0,3,2,3],[0,4,2,3]],dtype=torch.int32)
            inp=SparseTensor(torch.randn(4,model.in_channels),coords,torch.Size([1,model.in_channels]))
            cond=torch.randn(1,8,model.cond_channels)
            out=model(inp,torch.tensor([500.]),cond).feats
            scope="full sparse transformer; CPU attention substitute"
        elif kind=="SparseStructureFlowModel":
            from trellis2.modules.attention import config
            config.BACKEND="sdpa"
            # Do not run the full 4096-token dense transformer on 4 CPU cores.
            # Use the real first transformer block and eight original RoPE phases.
            x=torch.randn(1,8,model.in_channels)
            h=model.input_layer(x).to(model.dtype)
            t=model.t_embedder(torch.tensor([500.]))
            if model.share_mod:t=model.adaLN_modulation(t)
            cond=torch.randn(1,8,model.cond_channels).to(model.dtype)
            out=model.blocks[0](h,t.to(model.dtype),cond,model.rope_phases[:8])
            scope="dense transformer first block; CPU SDPA"
        elif kind=="SparseStructureDecoder":
            x=torch.randn(1,model.latent_channels,2,2,2)
            out=model(x)
            scope="full dense sparse-structure decoder"
        else:raise ValueError(kind)
        raw=out.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        return hashlib.sha256(memoryview(raw)).hexdigest(),scope

def main():
    p=argparse.ArgumentParser();p.add_argument("--name",choices=NAMES,required=True);a=p.parse_args()
    setup(ROOT/"trellis2")
    import trellis2.models as models
    from huggingface_hub import hf_hub_download
    repo="microsoft/TRELLIS-image-large" if a.name==NAMES[-1] else "microsoft/TRELLIS.2-4B"
    cfgpath=Path(hf_hub_download(repo,f"ckpts/{a.name}.json"))
    path=Path(hf_hub_download(repo,f"ckpts/{a.name}.safetensors"))
    with path.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    assert sha in ACCEPTED and path.stat().st_size==ACCEPTED[sha],(a.name,sha)
    raw=cfgpath.read_bytes()
    blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    assert blob in CONFIGS,(a.name,blob)
    cfg=json.loads(raw);kind=cfg["name"]
    expected="SparseStructureDecoder" if a.name==NAMES[-1] else ("SparseStructureFlowModel" if a.name==NAMES[-2] else "SLatFlowModel")
    assert kind==expected
    factory=lambda:models.__getattr__(kind)(**cfg["args"])
    torch.set_num_threads(4)
    print("P16_FILE "+json.dumps({"name":a.name,"sha256":sha,"bytes":ACCEPTED[sha],"config_blob":blob}),flush=True)
    reference=None
    for mode in ("stock","copy","assign"):
        torch.manual_seed(170);t=time.perf_counter();generated=[]
        if mode=="stock":m=stock_load(factory,path)
        elif kind=="SparseStructureFlowModel":m,generated=load_dense(factory,path,mode)
        else:m=materialize(prepare_flow(factory) if kind=="SLatFlowModel" else prepare(factory),path,mode)
        elapsed=time.perf_counter()-t;t=time.perf_counter()
        fp=full_fingerprint(m);m.eval();out,scope=smoke(m,kind)
        verify=time.perf_counter()-t
        key=(fp,out)
        if reference is None:reference=key
        assert key==reference,(a.name,mode,"tensor, generated state, or output mismatch")
        print("P16_RESULT "+json.dumps({"name":a.name,"mode":mode,"load_s":elapsed,
            "verify_and_smoke_s":verify,"tensors":fp["tensors"],"materialized_bytes":fp["bytes"],
            "hidden_tensors":len(fp["hidden"]),"generated_buffers":generated,
            "state_sha256":fp["sha256"],"output_sha256":out,"scope":scope,"exact":True}),flush=True)
        del m;gc.collect()
if __name__=="__main__":main()
