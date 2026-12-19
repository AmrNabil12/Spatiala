import os,sys,json,tempfile,types,subprocess,shutil
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"runpod"),str(ROOT)]
import production_defaults as d
import production_overlay as o
import p42_stage_profiles as ref
from p42_lower_overlay import patch_start
from gpu_policy import validate_device
def main():
    src=(ROOT/"runpod/p42_stage_profiles.py").read_text()
    p=types.ModuleType("production_profiles")
    exec(o.profile_patch(src),p.__dict__)
    assert p.PROFILES==ref.PROFILES and p.LOWER_PROFILES==ref.LOWER_PROFILES
    checks=0
    for tier in (24,48):
        env=d.effective_settings(tier,{"HF_TOKEN":"not-printed","SPATIALA_CROSS_KV_CACHE":"0","SPATIALA_GPU_TIER":str(tier)})
        assert "HF_TOKEN" not in env and env["SPATIALA_CROSS_KV_CACHE"]=="1"
        assert env["SPATIALA_CROSS_KV_CACHE_MIB"]==("128" if tier==48 else "64")
        assert env["SPATIALA_DEFER_RESIDUAL"]==("1" if tier==48 else "0")
        assert env["SPATIALA_TRANSPORT"]=="runpod_queue_drive"
        assert env["SPATIALA_1536_SPARSE_SDPA"]==("1" if tier==48 else "0")
        assert all(env[key]=="0" for key in ("SPATIALA_1536_LR_SDPA_MATH","SPATIALA_1536_LR_SDPA_EFFICIENT_BF16","SPATIALA_1536_HR_SDPA_MATH","SPATIALA_1536_HR_SDPA_HYBRID"))
        assert d.effective_settings(tier,{"SPATIALA_1536_LR_SDPA_MATH":"1"})["SPATIALA_1536_LR_SDPA_MATH"]=="0"
        with patch.dict(os.environ,env,clear=True):
            for kind in ("512","1024","1024_cascade","1536_cascade"):
                if tier==24 and kind=="1536_cascade":assert not p.enabled(kind);continue
                assert p.enabled(kind)
                expect=ref.PROFILES if kind=="1536_cascade" else ref.LOWER_PROFILES
                before=dict(os.environ)
                for name,(_,flags) in expect.items():
                    with p.stage(kind,name):
                        assert all(os.getenv(k)==v for k,v in flags.items())
                    assert dict(os.environ)==before
                    checks+=1
                # Original tier routing remains intact.
                resolution=4096 if tier==48 and kind!="1536_cascade" else 2048
                assert validate_device("test",tier*1024**3,pipeline_type=kind,texture_size=resolution)["tier"]==tier
    assert d.native_plan(48,(8,9))=="p41-ada"
    assert all(d.native_plan(24,c)=="p42-multiarch" for c in ((8,6),(8,9),(12,0)))
    assert d.native_plan(48,(8,6))=="p42-multiarch"
    try:d.native_plan(24,(7,5))
    except ValueError:pass
    else:raise AssertionError("unsupported native device accepted")
    start=(ROOT/"runpod/start.sh").read_text().replace("python -c 'import torch; from gpu_policy import validate_cuda; print(validate_cuda(torch))'","python -c 'import torch; from gpu_policy import validate_cuda; print(validate_cuda(torch))'\npython -c 'import torch; assert torch.cuda.get_device_capability(0)==(8,9), \"P27-P39 experimental image requires Ada SM89\"'")
    start=o.start_patch(patch_start(start))
    # Avoid reopening a locked temporary file on Windows. Resolve Git Bash
    # from PATH before Windows can select the WSL launcher in System32.
    subprocess.run([shutil.which("bash") or "bash", "-n"], input=start.encode(), check=True)
    # Verify no production sampler wrapping, report or extra RNG draws,
    # even if a stale texture seed was supplied.
    import torch
    tex=types.ModuleType("prod_texture")
    fake=types.ModuleType("geometry_fingerprint")
    def unexpected(*args,**kwargs):
        raise AssertionError("production must not fingerprint texture tensors")
    fake.fingerprint_value=unexpected
    with patch.dict(sys.modules,{"geometry_fingerprint":fake}):
        exec(o.texture_patch((ROOT/"runpod/texture_noise_probe.py").read_text()),tex.__dict__)
    def sample():
        return torch.randn(32)
    sampler=types.SimpleNamespace(sample=sample)
    engine=types.SimpleNamespace(_pipeline=types.SimpleNamespace(tex_slat_sampler=sampler))
    saved=torch.random.get_rng_state()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for stale in ({},{"SPATIALA_TEXTURE_NOISE_SEED":"43"}):
                with patch.dict(os.environ,{"SPATIALA_PRODUCTION_DEFAULTS":"1","SPATIALA_TEXTURE_ATTN_MODE":"native",**stale},clear=True):
                    for kind in ("512","1024","1024_cascade","1536_cascade"):
                        torch.manual_seed(42)
                        torch.randn(123)  # simulate prior stages consuming RNG
                        state=torch.random.get_rng_state()
                        expected=sample()
                        expected_state=torch.random.get_rng_state()
                        torch.random.set_rng_state(state)
                        with tex.texture_noise_probe(tmp,engine,types.SimpleNamespace(pipeline_type=kind,seed=42)):
                            assert sampler.sample is sample
                            assert torch.equal(sampler.sample(),expected)
                        assert sampler.sample is sample
                        assert torch.equal(torch.random.get_rng_state(),expected_state)
                        assert not list(Path(tmp).iterdir())
    finally:
        torch.random.set_rng_state(saved)
    print("PRODUCTION_DEFAULTS "+json.dumps({"stage_scopes":checks,"P41_P42_profiles_exact":True,"tier_routing":True,"vanilla_texture_rng_all_pipelines":True,"no_production_texture_diagnostics":True,"native_selection":True,"environment_restoration":True,"GPU_execution":False}))
if __name__=="__main__":main()
