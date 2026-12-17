"""Runtime P13/P14/P16 weight loader. Exact validated checkpoint allowlist.
Never uses direct assignment or parallel constructors. No remote code changes.
"""
import hashlib
import logging
import os
from pathlib import Path
import time
import torch
from safetensors.torch import load_file
from weight_loading_cpu_candidate import prepare,materialize,fingerprint,Ineligible,tensor_signature
LOG=logging.getLogger(__name__)
# Model basename: checkpoint SHA256, bytes, config Git blob SHA1, loaded state fingerprint, class.
KNOWN={
"shape_dec_next_dc_f16c32_fp16":("e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581",948490494,"e46164e905de0e68328f5f4b1f128b8dac608d97","6a44e4630bdf3d10974594f0c1a5c4dce11010ca01e555d6aa8e652029dc4853","FlexiDualGridVaeDecoder"),
"tex_dec_next_dc_f16c32_fp16":("97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c",948458812,"e17107bef522e2aded7b3bc22ef421b57e16e779","89f26be7f60fa398566405abca3e39aac026c1def20ce669d0873f5a4b7d987d","SparseUnetVaeDecoder"),
"slat_flow_img2shape_dit_1_3B_512_bf16":("ec5e0917ef9b7e25ad51dffc7d19687a42019871f94239f2fa7f86264c55b70f",2584574424,"6e39aacbf7bd43d16d3dad35c95d43c0b17d6a4f","d0ff7434471614b6373be5c5a0fc2fcfd9d1efa1aaf6b1539799ef2c2698eab1","SLatFlowModel"),
"slat_flow_img2shape_dit_1_3B_1024_bf16":("07cd0596f634c5adc1890023d16023afc5eed02fb84b22bb23aff5bf0030fbbd",2584574424,"cfd8d761e89aad595e97ec0cfe4b8469c9053583","1ce861b2f7802c85a25d0ef1ae80c8e869476439e8a8aac0d77820e82b116d8c","SLatFlowModel"),
"slat_flow_imgshape2tex_dit_1_3B_512_bf16":("8371aa1c5d13be79dcd5ddfd2cf3835e902e204dc34427169a1c702828e1a94d",2584672728,"b260bbc6cce80ccd7b61e32a40474225522b2043","ae3da05c358e787686c541bed230cd310ae0ae07479dfb2edaae4742be5c3ff1","SLatFlowModel"),
"slat_flow_imgshape2tex_dit_1_3B_1024_bf16":("580401269059a339b8318ab9ced459a13ba63391721c83a6c383198c29e77686",2584672728,"d949ce887c62645f6a927ee66bba2a0df56e383e","24e792607e190846eec0adc91e0b9f24365a6226578211d502507cdbc26ca438","SLatFlowModel"),
"ss_flow_img_dit_1_3B_64_bf16":("ca01377c485bec418076d38ee80166d32dc776d744f2553b835cba1e97a7abf6",2584426920,"f71c87cda44a9a940fa3a2d250a0944d606d2245","3ab70770caf6e5dc207b4ce3d61c650fb07d524543c52943c6315fe8cfe0a6b6","SparseStructureFlowModel"),
"ss_dec_conv3d_16l8_fp16":("1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a",147591972,"9f3affaf13ab29fe48105229da9fab72ea8de716","e25629b3d68190845f17fbfcbef26d03521e7ed7f8c772d8534ebd9c565c1508","SparseStructureDecoder"),
}
def git_blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()

def file_sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for data in iter(lambda:f.read(8*1024**2),b""):h.update(data)
    return h.hexdigest()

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


def load_verified(path,config_file,model_file,config,factory,kwargs):
    name=Path(path).name
    if name not in KNOWN or kwargs:
        raise Ineligible("unqualified checkpoint or constructor overrides: "+name)
    expected,size,blob,state_hash,kind=KNOWN[name]
    start=time.perf_counter()
    if config["name"]!=kind or git_blob(Path(config_file).read_bytes())!=blob:
        raise RuntimeError("P13 checkpoint configuration changed: "+name)
    # Hash-addressed HF blob hydration already verifies SHA256. Repeat file
    # verification explicitly for this initial experimental GPU qualification.
    if Path(model_file).stat().st_size!=size or file_sha(model_file)!=expected:
        raise RuntimeError("P13 checkpoint file identity mismatch: "+name)
    checked=time.perf_counter()
    if kind=="SparseStructureFlowModel":
        model,generated=load_dense(factory,model_file,"copy")
    else:
        model=materialize(prepare_flow(factory) if kind=="SLatFlowModel" else prepare(factory),model_file,"copy")
        generated=[]
    loaded=time.perf_counter()
    # Full fingerprints include tensor names, dtypes, layouts, strides and bytes.
    # Fail closed if the installed runtime disagrees with our CPU reference.
    fp=fingerprint(model)
    if fp["sha256"]!=state_hash:
        # The dense RoPE buffer is generated, not part of the checkpoint;
        # CPU vector-math implementations can differ across host architectures.
        # If the full CPU reference hash differs, still require exact checkpoint
        # bytes after the original dtype conversion AND exact local regeneration.
        if kind!="SparseStructureFlowModel" or generated!=["rope_phases"]:
            raise RuntimeError("P13 loaded state fingerprint mismatch: "+name+" got "+fp["sha256"]+" expected "+state_hash)
        state=load_file(str(model_file),device="cpu")
        actual=model.state_dict()
        if set(actual)-set(state)!={"rope_phases"} or set(state)-set(actual):
            raise RuntimeError("P13 unexpected missing dense state")
        for key,src in state.items():
            dest=actual[key]
            ref=src.to(dest.dtype).contiguous()
            if not torch.equal(ref.reshape(-1).view(torch.uint8),dest.contiguous().reshape(-1).view(torch.uint8)):
                raise RuntimeError("P13 checkpoint tensor mismatch: "+key)
        from trellis2.modules.attention.rope import RotaryPositionEmbedder
        with torch.device("cpu"):
            rope=RotaryPositionEmbedder(model.model_channels//model.num_heads,3)
            coords=torch.meshgrid(*[torch.arange(model.resolution) for _ in range(3)],indexing="ij")
            ref=rope(torch.stack(coords,dim=-1).reshape(-1,3))
        dest=actual["rope_phases"]
        if tensor_signature(ref)!=tensor_signature(dest) or not torch.equal(ref.contiguous().reshape(-1).view(torch.uint8),dest.contiguous().reshape(-1).view(torch.uint8)):
            raise RuntimeError("P13 locally generated dense RoPE buffer mismatch")
        LOG.info("P13 dense RoPE host fingerprint differs from reference; all checkpoint tensors and locally regenerated buffer verified exactly")
    # Check hidden sparse RoPE frequency attributes against an independent CPU
    # reconstruction using the original deterministic constructor.
    from trellis2.modules.sparse.attention.rope import SparseRotaryPositionEmbedder
    hidden=0
    for module in model.modules():
        if type(module) is SparseRotaryPositionEmbedder:
            with torch.device("cpu"):
                ref=SparseRotaryPositionEmbedder(module.head_dim,module.dim,module.rope_freq).freqs
            if module.freqs.device.type!="cpu" or not torch.equal(ref, module.freqs):
                raise RuntimeError("P13 generated sparse RoPE mismatch: "+name)
            hidden+=1
    LOG.info("P13 verified model=%s checkpoint=%s state=%s tensors=%d hidden_rope=%d generated=%s file_verify_s=%.3f load_s=%.3f state_verify_s=%.3f",
        name,expected,fp["sha256"],fp["tensors"],hidden,generated,checked-start,loaded-checked,time.perf_counter()-loaded)
    return model

def patch_loader(src):
    old="    model = __getattr__(config['name'])(**config['args'], **kwargs)"
    if src.count(old)!=1:raise ValueError("unexpected stock weight loader")
    new="""    if os.getenv("SPATIALA_VERIFIED_META_LOAD") == "1":
        from verified_weight_loader import load_verified
        factory = lambda: __getattr__(config['name'])(**config['args'], **kwargs)
        return load_verified(path,config_file,model_file,config,factory,kwargs)
"""+old
    out=src.replace(old,new,1);compile(out,"models/__init__.py","exec");return out
