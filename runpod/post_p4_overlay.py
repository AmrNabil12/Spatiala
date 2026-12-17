"""P11-P17 lightweight patch of exact accepted P4-P10 worker. CPU build only."""
import os
import sys
from pathlib import Path
import hashlib
import importlib.metadata
import shutil
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"tools"))
sys.path.insert(0,"/app")
from memory_only import patched_decoder, verify_native_contract
from inference_runtime_patch import PATCHES
from attention_storage_cpu_candidate import patch_attention,patch_metadata
from terminal_coords_cpu_candidate import patch as terminal_patch
from flex_forward_cpu_candidate import patch as flex_patch
from verified_weight_loader import patch_loader,git_blob
BASE="a7670f0359e34c1ce5de502521fd53180ad15579"
def main():
    if os.environ.get("SPATIALA_REVISION")!=BASE:raise RuntimeError("wrong inherited worker")
    root=Path("/opt/TRELLIS.2/trellis2")
    stock=HERE/"trellis2"
    planned={}
    for rel,fn in {
        "models/sc_vaes/sparse_unet_vae.py":terminal_patch,
        "modules/sparse/attention/modules.py":patch_attention,
        "modules/sparse/attention/full_attn.py":patch_metadata,
        "models/__init__.py":patch_loader,
    }.items():
        raw=(stock/rel).read_text()
        if rel.endswith("sparse_unet_vae.py"):raw=patched_decoder(raw)
        if rel in PATCHES:raw=PATCHES[rel](raw)
        p=root/rel
        if p.read_text()!=raw:raise RuntimeError("inherited source mismatch: "+rel)
        planned[p]=fn(raw)
    verify_native_contract()
    flex=Path(importlib.metadata.distribution("flex_gemm").locate_file("flex_gemm/ops/spconv/submanifold_conv3d.py"))
    if git_blob(flex.read_bytes())!="5e20012b6a53c908f4e1365ea388173691313136":
        raise RuntimeError("unexpected FlexGEMM Python source")
    planned[flex]=flex_patch(flex.read_text())
    queue=Path("/app/queue_handler.py")
    raw=queue.read_text()
    anchor='"P4_SCHED_POLICY", "P4_PACK_MODE")'
    if raw.count(anchor)!=1:raise RuntimeError("unexpected inherited timing flags")
    planned[queue]=raw.replace(anchor,anchor[:-1]+', "SPATIALA_FLEXGEMM_FORWARD_ONLY", "SPATIALA_REUSE_QKV_STORAGE", "SPATIALA_FLASH_METADATA_REUSE", "SPATIALA_TERMINAL_COORDS_ONLY", "SPATIALA_VERIFIED_META_LOAD")',1)
    for p,s in planned.items():compile(s,str(p),"exec")
    for p,s in planned.items():p.write_text(s)
    for f in ("weight_loading_cpu_candidate.py","flex_forward_cpu_candidate.py","attention_storage_cpu_candidate.py","terminal_coords_cpu_candidate.py"):
        shutil.copyfile(HERE/"tools"/f,Path("/app")/f)
    shutil.copyfile(HERE/"verified_weight_loader.py",Path("/app/verified_weight_loader.py"))
    print("P11-P17 verified inherited sources, patched Python only; retained xatlas and custom UV padding",flush=True)
if __name__=="__main__":main()
