"""Port accepted P41 stage paths to lower pipelines, preserve the 48GB image."""
import os,sys,subprocess,shutil,hashlib,importlib.metadata
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE="9d818781aa00c0f97e4f20cc49eb6d9552f4fe07"
def one(s,a,b):
    if s.count(a)!=1:raise ValueError("unexpected P42 anchor "+a[:150])
    return s.replace(a,b,1)
def patch_pipeline(s):
    # Exact existing offload/restore logic, now available before texture
    # decoding of a 1024-resolution mesh on a low-memory worker.
    a="        if enabled() and self.low_vram and resolution >= 1280:"
    b="""        from p41_stage_profiles import lower_enabled
        if enabled() and self.low_vram and (resolution >= 1280 or (resolution >= 1024 and lower_enabled("1024_cascade"))):"""
    out=one(s,a,b)
    compile(out,"trellis2_image_to_3d.py","exec");return out
def patch_server(s):
    # 1024 single/cascade both encode 512 then 1024 conditioning; 512
    # performs one call and must retain the original residency behavior.
    a='            or pipeline_type != "1536_cascade" or not pipeline.low_vram):'
    b='            or not (pipeline_type == "1536_cascade" or (pipeline_type in ("1024","1024_cascade") and _p42_lower_enabled(pipeline_type))) or not pipeline.low_vram):'
    s=one(s,'    """Avoid one redundant model round trip between the two adjacent encodes."""\n','    """Avoid one redundant model round trip between the two adjacent encodes."""\n    from p41_stage_profiles import lower_enabled as _p42_lower_enabled\n')
    s=one(s,a,b)
    # Preserve the original attention and material support guards.
    compile(s,"server.py","exec");return s
def patch_queue(s):
    a='"SPATIALA_P41_BEST_STAGES")'
    s=one(s,a,a[:-1]+', "SPATIALA_P42_LOWER_STAGES")')
    compile(s,"queue_handler.py","exec");return s
def patch_start(s):
    a="""python -c 'import torch; assert torch.cuda.get_device_capability(0)==(8,9), "P27-P39 experimental image requires Ada SM89"'"""
    b="""python -c 'import os,torch; from gpu_policy import validate_cuda; assert validate_cuda(torch)["tier"]==24, "P42 requires a 24 GB worker"; assert torch.cuda.get_device_capability(0) in ((8,6),(8,9),(12,0)), "P42 supports SM86, SM89, SM120"; assert os.getenv("SPATIALA_P42_LOWER_STAGES")=="1", "P42 lower stage profile required"; assert not os.getenv("SPATIALA_TEXTURE_NOISE_SEED"), "Remove 1536-only texture noise override"'"""
    return one(s,a,b)
def run():
    if os.getenv("SPATIALA_REVISION")!=BASE:raise ValueError("wrong P41 base")
    app=Path("/app")
    p=app/"p41_stage_profiles.py"
    if p.read_bytes()!=(HERE/"p41_stage_profiles.py").read_bytes():
        raise ValueError("P41 profile inheritance mismatch")
    pipeline=Path("/opt/TRELLIS.2/trellis2/pipelines/trellis2_image_to_3d.py")
    plan={pipeline:patch_pipeline(pipeline.read_text()),app/"server.py":patch_server((app/"server.py").read_text()),
          app/"queue_handler.py":patch_queue((app/"queue_handler.py").read_text()),
          app/"start.sh":patch_start((app/"start.sh").read_text())}
    for path,s in plan.items():path.write_text(s)
    shutil.copy2(HERE/"p42_stage_profiles.py",p)
    print("P42 lower-stage profiles and 24 GB residency safeguards installed; inherited P41 exporter/xatlas unchanged",flush=True)
if __name__=="__main__":run()
