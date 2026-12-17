"""P14 CPU-only strict loading of the actual HR shape transformer.
Reconstruct only known deterministic, unregistered sparse RoPE frequency tensors
using the same original constructor. All other hidden state is rejected.
"""
import hashlib
import json
from pathlib import Path
import sys
import time
import gc
import torch
from weight_loading_cpu_candidate import prepare,materialize,stock_load,fingerprint,Ineligible,tensor_signature
from inference_runtime_probe import setup

ROOT=Path(__file__).resolve().parents[1]
NAME="slat_flow_img2shape_dit_1_3B_1024_bf16"
SHA="07cd0596f634c5adc1890023d16023afc5eed02fb84b22bb23aff5bf0030fbbd"
SIZE=2584574424

def prepare_flow(factory):
    from trellis2.modules.sparse.attention.rope import SparseRotaryPositionEmbedder
    removed=[]
    def skeleton():
        model=factory()
        for module in model.modules():
            if type(module) is SparseRotaryPositionEmbedder:
                original=module.freqs
                if not original.is_meta:raise Ineligible("expected meta RoPE tensor")
                with torch.device("cpu"):
                    fresh=SparseRotaryPositionEmbedder(module.head_dim,module.dim,module.rope_freq)
                if tensor_signature(original)!=tensor_signature(fresh.freqs):
                    raise Ineligible("RoPE schema mismatch")
                # Exclude this explicitly known field from the generic strict checker;
                # put it back immediately after strict structural validation.
                del module.freqs
                removed.append((module,fresh.freqs))
        return model
    model=prepare(skeleton)
    if len(removed)!=model.num_blocks:raise Ineligible("unexpected RoPE module count")
    for module,tensor in removed:module.freqs=tensor
    return model

def full_fingerprint(model):
    result=fingerprint(model)
    hidden=[]
    for name,mod in model.named_modules():
        for field,val in vars(mod).items():
            if isinstance(val,torch.Tensor):
                assert val.device.type=="cpu" and not val.is_meta
                h=hashlib.sha256(val.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
                hidden.append((name,field,tensor_signature(val),h))
    result["hidden"]=hidden
    return result

def evaluate(factory,checkpoint):
    from trellis2.modules.sparse.basic import SparseTensor
    import os
    torch.set_num_threads(4)
    reference=None
    for mode in ("stock","copy","assign"):
        torch.manual_seed(170)
        t=time.perf_counter()
        if mode=="stock":m=stock_load(factory,checkpoint)
        else:m=materialize(prepare_flow(factory),checkpoint,mode)
        elapsed=time.perf_counter()-t
        t=time.perf_counter()
        fp=full_fingerprint(m)
        m.eval()
        torch.manual_seed(42)
        coords=torch.tensor([[0,1,2,3],[0,2,2,3],[0,3,2,3],[0,4,2,3]],dtype=torch.int32)
        feats=torch.randn(4,m.in_channels)
        inp=SparseTensor(feats,coords,torch.Size([1,m.in_channels]))
        cond=torch.randn(1,8,m.cond_channels)
        # Actual 30-block transformer with the identical CPU attention substitute
        # in every mode. No claim about CUDA attention kernel equivalence.
        with torch.no_grad():
            out=m(inp,torch.tensor([500.]),cond)
        out_hash=hashlib.sha256(out.feats.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        elapsed_verify=time.perf_counter()-t
        key=(fp,out_hash)
        if reference is None:reference=key
        assert key==reference,(mode,"full model, hidden RoPE state or forward output differs")
        print("P14_FLOW "+json.dumps({"mode":mode,"load_s":elapsed,"verify_and_forward_s":elapsed_verify,
            "tensors":fp["tensors"],"materialized_bytes":fp["bytes"],"hidden_tensors":len(fp["hidden"]),
            "sha256":fp["sha256"],"output_sha256":out_hash,"exact":True}),flush=True)
        del m,inp,out;gc.collect()

def main():
    setup(ROOT/"trellis2")
    import trellis2.models as models
    from huggingface_hub import hf_hub_download
    repo="microsoft/TRELLIS.2-4B"
    cfgpath=Path(hf_hub_download(repo,f"ckpts/{NAME}.json"))
    checkpoint=Path(hf_hub_download(repo,f"ckpts/{NAME}.safetensors"))
    with checkpoint.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    assert sha==SHA and checkpoint.stat().st_size==SIZE,(sha,checkpoint.stat().st_size)
    raw=cfgpath.read_bytes()
    blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    assert blob in {"ab2a8b183fd4fd5213e9898a7f499c7c857b1a86","e46164e905de0e68328f5f4b1f128b8dac608d97","e17107bef522e2aded7b3bc22ef421b57e16e779","6e39aacbf7bd43d16d3dad35c95d43c0b17d6a4f","b260bbc6cce80ccd7b61e32a40474225522b2043","cfd8d761e89aad595e97ec0cfe4b8469c9053583","d949ce887c62645f6a927ee66bba2a0df56e383e","f71c87cda44a9a940fa3a2d250a0944d606d2245"},blob
    cfg=json.loads(raw);assert cfg["name"]=="SLatFlowModel" and cfg["args"]["pe_mode"]=="rope"
    print("P14_FILE "+json.dumps({"sha256":sha,"bytes":SIZE,"config_blob":blob,"blocks":cfg["args"]["num_blocks"]}),flush=True)
    evaluate(lambda:models.__getattr__(cfg["name"])(**cfg["args"]),checkpoint)
if __name__=="__main__":main()
