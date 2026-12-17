"""Install production defaults onto the exact GPU-qualified P42 runtime."""
import os,sys,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE="b5f6077a2355c51967de189d3b3a64c7cd7d6fcf"
def one(s,a,b):
    if s.count(a)!=1:raise ValueError("unexpected production anchor "+a[:140])
    return s.replace(a,b,1)
def start_patch(s):
    a="""python -c 'import os,torch; from gpu_policy import validate_cuda; assert validate_cuda(torch)["tier"]==24, "P42 requires a 24 GB worker"; assert torch.cuda.get_device_capability(0) in ((8,6),(8,9),(12,0)), "P42 supports SM86, SM89, SM120"; assert os.getenv("SPATIALA_P42_LOWER_STAGES")=="1", "P42 lower stage profile required"; assert not os.getenv("SPATIALA_TEXTURE_NOISE_SEED"), "Remove 1536-only texture noise override"'"""
    s=one(s,a,"# Production GPU/tier validation and defaults installed before transport setup.")
    a='python "$(dirname "\${BASH_SOURCE[0]}")/deployment_revision.py"'.replace(r"\$","$")
    return one(s,a,a+'\n# Resolve the actual device once; abort on validation/native selection failure.\nPRODUCTION_DEFAULTS=$(python /app/production_defaults.py)\neval "$PRODUCTION_DEFAULTS"\nunset PRODUCTION_DEFAULTS')
def profile_patch(s):
    # 48GB lower-pipeline requests (4096 texture routing) use the conservative
    # lower inference profiles. The existing lower_enabled helper retains its
    # 24GB-only meaning for P42's mesh offload and conditioning changes.
    a='def enabled(pipeline_type):\n    return lower_enabled(pipeline_type) or (os.getenv("SPATIALA_P41_BEST_STAGES")=="1" and pipeline_type=="1536_cascade")'
    b='''def use_lower_profile(pipeline_type):
    return lower_enabled(pipeline_type) or (
        os.getenv("SPATIALA_PRODUCTION_DEFAULTS")=="1"
        and os.getenv("SPATIALA_GPU_TIER")=="48"
        and pipeline_type in LOWER_PIPELINES)

def enabled(pipeline_type):
    return use_lower_profile(pipeline_type) or (os.getenv("SPATIALA_P41_BEST_STAGES")=="1" and pipeline_type=="1536_cascade")'''
    s=one(s,a,b)
    s=one(s,"LOWER_PROFILES if lower_enabled(pipeline_type) else PROFILES","LOWER_PROFILES if use_lower_profile(pipeline_type) else PROFILES")
    s=one(s,"        if lower_enabled(pipeline_type):\n            names=names+","        if use_lower_profile(pipeline_type):\n            names=names+")
    compile(s,"p41_stage_profiles.py","exec");return s
def texture_patch(s):
    a='    setting = os.getenv("SPATIALA_TEXTURE_NOISE_SEED")'
    b=a+'''
    # Production follows upstream's continuing global RNG for every pipeline.
    # Bypass the diagnostic wrapper, including noise replacement and fingerprints.
    # Explicit diagnostic behavior remains available outside production.
    if os.getenv("SPATIALA_PRODUCTION_DEFAULTS")=="1":
        yield
        return'''
    s=one(s,a,b)
    compile(s,"texture_noise_probe.py","exec");return s
def run():
    if os.getenv("SPATIALA_REVISION")!=BASE:raise ValueError("wrong qualified P42 image")
    app=Path("/app")
    profile=app/"p41_stage_profiles.py"
    if profile.read_bytes()!=(HERE/"p42_stage_profiles.py").read_bytes():raise ValueError("unexpected stage implementation")
    tex=app/"texture_noise_probe.py"
    if tex.read_bytes()!=(HERE/"texture_noise_probe.py").read_bytes():raise ValueError("unexpected texture implementation")
    plan={profile:profile_patch(profile.read_text()),tex:texture_patch(tex.read_text()),
          app/"start.sh":start_patch((app/"start.sh").read_text())}
    for path,s in plan.items():path.write_text(s)
    shutil.copy2(HERE/"production_defaults.py",app/"production_defaults.py")
    print("Production overlay: unchanged P41/P42 inference kernels; automatic tier and stage defaults",flush=True)
if __name__=="__main__":run()
