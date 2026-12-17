"""Exercise qualified runtime loader with actual accepted checkpoint and untrusted fallback."""
import hashlib,json,os,sys,tempfile,types
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from inference_runtime_probe import setup
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runpod"))
from qualified_fast_load import patch
from verified_blob_receipt import record_verified
from weight_loading_cpu_candidate import fingerprint
def main():
    setup(ROOT/"trellis2")
    import trellis2.models as models
    m=types.ModuleType("qualified_loader")
    src=(ROOT/"runpod/verified_weight_loader.py").read_text()
    exec(compile(patch(src),"verified_weight_loader.py","exec"),m.__dict__)
    torch.set_num_threads(4)
    name="ss_dec_conv3d_16l8_fp16";repo="microsoft/TRELLIS-image-large"
    config_path=Path(hf_hub_download(repo,"ckpts/"+name+".json"))
    ckpt=Path(hf_hub_download(repo,"ckpts/"+name+".safetensors"))
    config=json.loads(config_path.read_text())
    factory=lambda:models.__getattr__(config["name"])(**config["args"])
    expected,size,blob,state_hash,kind=m.KNOWN[name]
    assert m.file_sha(ckpt)==expected and ckpt.stat().st_size==size
    os.environ.update(SPATIALA_WEIGHT_RECEIPT_REUSE="1",SPATIALA_QUALIFIED_FAST_LOAD="0")
    reference=m.load_verified(name,config_path,ckpt,config,factory,{})
    ref=fingerprint(reference);assert ref["sha256"]==state_hash;del reference
    record_verified(ckpt,{"bytes":size,"sha256":expected})
    os.environ["SPATIALA_QUALIFIED_FAST_LOAD"]="1"
    calls={"file":0,"state":0}
    old_file,old_state=m.file_sha,m.fingerprint
    def f(*a):calls["file"]+=1;return old_file(*a)
    def s(*a):calls["state"]+=1;return old_state(*a)
    m.file_sha=f;m.fingerprint=s
    fast=m.load_verified(name,config_path,ckpt,config,factory,{})
    assert fingerprint(fast)==ref and calls=={"file":0,"state":0}
    del fast
    os.environ["SPATIALA_WEIGHT_RECEIPT_REUSE"]="0"
    fallback=m.load_verified(name,config_path,ckpt,config,factory,{})
    assert fingerprint(fallback)==ref and calls=={"file":1,"state":1}
    with tempfile.TemporaryDirectory() as d:
        bad=Path(d)/"wrong.json";bad.write_bytes(config_path.read_bytes()+b"\n")
        try:m.load_verified(name,bad,ckpt,config,factory,{})
        except RuntimeError as e:assert "configuration changed" in str(e)
        else:raise AssertionError("bad config accepted")
    print("P23_QUALIFIED exact actual checkpoint; no repeat scans on trusted receipt; full fallback; invalid config rejected",flush=True)
if __name__=="__main__":main()
