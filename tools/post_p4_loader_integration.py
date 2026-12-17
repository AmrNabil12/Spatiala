"""Verify the actual runtime loader through stock from_pretrained API on real weights."""
import os
from pathlib import Path
import sys
import tempfile
import shutil
import torch
from huggingface_hub import hf_hub_download
from inference_runtime_probe import setup
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runpod"))
from verified_weight_loader import patch_loader,KNOWN
from weight_loading_cpu_candidate import fingerprint
def main():
    name="ss_dec_conv3d_16l8_fp16"
    remote="microsoft/TRELLIS-image-large"
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"trellis2";shutil.copytree(ROOT/"trellis2",root)
        p=root/"models/__init__.py";p.write_text(patch_loader(p.read_text()))
        setup(root)
        import trellis2.models as models
        torch.set_num_threads(4)
        ckpt=Path(d)/name
        for suffix in ("json","safetensors"):
            source=hf_hub_download(remote,"ckpts/"+name+"."+suffix)
            Path(str(ckpt)+"."+suffix).symlink_to(source)
        os.environ["SPATIALA_VERIFIED_META_LOAD"]="0"
        a=models.from_pretrained(str(ckpt));fp=fingerprint(a)
        del a
        os.environ["SPATIALA_VERIFIED_META_LOAD"]="1"
        b=models.from_pretrained(str(ckpt))
        assert fingerprint(b)==fp and fp["sha256"]==KNOWN[name][3]
        print("P11-P17 actual runtime loader integration: exact",flush=True)
        # Fail closed on wrong config.
        cfg=Path(str(ckpt)+".json");raw=cfg.read_bytes();cfg.unlink();cfg.write_bytes(raw+b"\n")
        try:models.from_pretrained(str(ckpt))
        except RuntimeError as e:assert "configuration changed" in str(e)
        else:raise AssertionError("accepted unknown config")
if __name__=="__main__":main()
