import os,sys,json
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"runpod"),str(ROOT/"tools")]
import p42_stage_profiles as p
import p41_stage_profiles as old
import p42_lower_overlay as o
from p41_overlay import patch_server as p41_server
from memory_only import patched_pipeline,patched_performance_pipeline
def main():
    checks=0
    class Pipeline:
        pass
    class Sink:
        @contextmanager
        def span(self,name):yield
    f=Pipeline()
    for name in ("sample_sparse_structure","sample_shape_slat","sample_shape_slat_cascade","sample_tex_slat","decode_shape_slat","decode_tex_slat"):
        def make(key):
            def run(fail=False):
                assert os.getenv("SPATIALA_CROSS_KV_CACHE_MIB")=="64"
                for k,v in p.LOWER_PROFILES[key][1].items():assert os.getenv(k)==v,(key,k)
                assert os.getenv("SPATIALA_FLEXGEMM_FORWARD_ONLY")=="1"
                assert os.getenv("SPATIALA_DEFER_RESIDUAL")=="0"
                if fail:raise RuntimeError("simulated")
                return key
            return run
        setattr(f,name,make(name))
    for kind in p.LOWER_PIPELINES:
        with patch.dict(os.environ,{"SPATIALA_P42_LOWER_STAGES":"1","SPATIALA_GPU_TIER":"24","SPATIALA_P41_BEST_STAGES":"0"}):
            before=dict(os.environ);sink=Sink()
            with p.capture(sink),p.pipeline_profiles(f,kind):
                names=["sample_sparse_structure","sample_shape_slat_cascade" if kind.endswith("cascade") else "sample_shape_slat","sample_tex_slat","decode_shape_slat","decode_tex_slat"]
                for n in names:
                    assert getattr(f,n)()==n;assert dict(os.environ)==before;checks+=1
                try:f.decode_shape_slat(fail=True)
                except RuntimeError:pass
                else:raise AssertionError("exception swallowed")
                assert dict(os.environ)==before
                for n in ("simplifying_mesh","exporter"):
                    with p.stage(kind,n):
                        assert os.getenv("SPATIALA_SIMPLIFY_COMPACTION")==("1" if n=="simplifying_mesh" else "0")
                        checks+=1
                assert len(sink.p41_profiles)==8
            assert dict(os.environ)==before and p.SINK.get() is None
    assert p.PROFILES==old.PROFILES
    with patch.dict(os.environ,{"SPATIALA_P42_LOWER_STAGES":"1","SPATIALA_GPU_TIER":"48","SPATIALA_P41_BEST_STAGES":"1"}):
        assert not p.enabled("1024_cascade") and p.enabled("1536_cascade")
    with patch.dict(os.environ,{"SPATIALA_P42_LOWER_STAGES":"0","SPATIALA_GPU_TIER":"24","SPATIALA_P41_BEST_STAGES":"0"}):
        assert not any(p.enabled(k) for k in p.LOWER_PIPELINES)
    s=p41_server((ROOT/"runpod/server.py").read_text());out=o.patch_server(s)
    assert 'pipeline_type != "1536_cascade"' in out # SDPA guards retained
    assert 'if pipeline_type == "1536_cascade" and not vanilla_export' in out
    raw=(ROOT/"trellis2/pipelines/trellis2_image_to_3d.py").read_text()
    raw=patched_performance_pipeline(patched_pipeline(raw))
    out=o.patch_pipeline(raw)
    assert "offload_meshes(meshes)" in out and "restore_meshes(meshes, mesh_devices)" in out
    q=(ROOT/"runpod/queue_handler.py").read_text().replace('"SPATIALA_WEIGHT_LOAD_THREADS")','"SPATIALA_WEIGHT_LOAD_THREADS", "SPATIALA_P41_BEST_STAGES")')
    o.patch_queue(q)
    start=(ROOT/"runpod/start.sh").read_text().replace("python -c 'import torch; from gpu_policy import validate_cuda; print(validate_cuda(torch))'","python -c 'import torch; from gpu_policy import validate_cuda; print(validate_cuda(torch))'\npython -c 'import torch; assert torch.cuda.get_device_capability(0)==(8,9), \"P27-P39 experimental image requires Ada SM89\"'")
    out=o.patch_start(start);assert '((8,6),(8,9),(12,0))' in out
    print("P42_LOWER "+json.dumps({"stage_checks":checks,"all_three_lower_pipelines":True,"env_restored":True,"p41_profiles_unchanged":True,"original_attention_guard_preserved":True,"native_gpu_executed":False}),flush=True)
if __name__=="__main__":main()
