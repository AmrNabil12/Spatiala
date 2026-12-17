import sys,os,types,ast,tempfile,subprocess,shutil,json
from pathlib import Path
from contextlib import contextmanager
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"runpod"),str(ROOT/"tools")]
import p41_stage_profiles as p
import p41_overlay as o
from texture_export_candidate import patch as p30
def main():
    old=dict(os.environ)
    os.environ["SPATIALA_P41_BEST_STAGES"]="1"
    class Fake:
        pass
    f=Fake();checks=[]
    for name in ("sample_sparse_structure","sample_shape_slat_cascade","sample_tex_slat","decode_shape_slat","decode_tex_slat"):
        def make(key):
            def call(*a,**kw):
                for k,v in p.PROFILES[key][1].items():assert os.getenv(k)==v,(key,k)
                checks.append(key)
                if kw.get("fail"):raise RuntimeError("simulated")
                return key
            return call
        setattr(f,name,make(name))
    class Sink:
        @contextmanager
        def span(self,name):
            checks.append(name);yield
    sink=Sink()
    before=dict(os.environ)
    with p.capture(sink),p.pipeline_profiles(f,"1536_cascade"):
        for name in p.PROFILES:
            if hasattr(f,name):
                assert getattr(f,name)()==name and dict(os.environ)==before
        try:f.decode_shape_slat(fail=True)
        except RuntimeError:pass
        else:raise AssertionError("exception lost")
        assert dict(os.environ)==before
        with p.stage("1536_cascade","simplifying_mesh"):assert os.getenv("SPATIALA_SIMPLIFY_COMPACTION")=="1"
        with p.stage("1536_cascade","exporter"):
            assert os.getenv("SPATIALA_SIMPLIFY_COMPACTION")=="0"
            assert os.getenv("SPATIALA_VANILLA_EXPORT")=="0"
            p.timed("test",lambda:None)
        assert len(sink.p41_profiles)==8
    assert dict(os.environ)==before and p.SINK.get() is None
    with p.stage("1024_cascade","exporter"):assert dict(os.environ)==before
    os.environ.clear();os.environ.update(old)
    o.patch_server((ROOT/"runpod/server.py").read_text())
    q=(ROOT/"runpod/queue_handler.py").read_text().replace('"SPATIALA_WEIGHT_LOAD_THREADS")','"SPATIALA_WEIGHT_LOAD_THREADS", "SPATIALA_NORMALIZED_KV_CACHE")')
    o.patch_queue(q)
    o.patch_material((ROOT/"runpod/material_support.py").read_text())
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);(d/"o_voxel").mkdir();shutil.copy2(ROOT/"o-voxel/o_voxel/postprocess.py",d/"o_voxel/postprocess.py")
        subprocess.run(["git","apply","--unidiff-zero",str(ROOT/"runpod/texture-padding.patch")],cwd=d,check=True)
        stock=(d/"o_voxel/postprocess.py").read_text()
        restored=o.restore_exporter(p30(stock),stock)
        assert restored==stock
        out=o.patch_exporter(restored)
        assert "extend_uv_padding(mask, base_color, metallic, roughness, alpha)" in out
        assert "SPATIALA_BAKE_SINGLE_TRANSFER" not in out and "SPATIALA_RASTER_REUSE_BUFFER" not in out
        # Strip timing With nodes and import: AST must exactly match baseline.
        class Strip(ast.NodeTransformer):
            def visit_With(self,node):
                if len(node.items)==1 and isinstance(node.items[0].context_expr,ast.Call) and isinstance(node.items[0].context_expr.func,ast.Name) and node.items[0].context_expr.func.id=="_p41_span":
                    return [self.visit(x) for x in node.body]
                return self.generic_visit(node)
            def visit_ImportFrom(self,node):
                return None if node.module=="p41_stage_profiles" else node
        assert ast.dump(Strip().visit(ast.parse(out)))==ast.dump(ast.parse(stock))
    # Test P34 selector with two distinct decorated function bodies.
    raw="""import os
if os.getenv('SPATIALA_FLEX_LOOP_HOIST')=='1':
    def sparse_submanifold_conv_fwd_masked_implicit_gemm_kernel():
        return 'hoisted'
else:
    def sparse_submanifold_conv_fwd_masked_implicit_gemm_kernel():
        return 'stock'


def sparse_submanifold_conv_fwd_masked_implicit_gemm():
    sparse_submanifold_conv_fwd_masked_implicit_gemm_kernel[grid](
        1)
"""
    compiled=o.patch_flex(raw)
    assert compiled.count("def sparse_submanifold_conv_fwd_masked_implicit_gemm_kernel(")==2
    assert "_p41_hoisted_kernel.cache = selected.cache" in compiled
    print("P41_PROFILE_TEST "+json.dumps({"stage_scopes":len(sink.p41_profiles),"exception_restoration":True,"other_pipeline_untouched":True,"exporter_ast_exact_after_removing_timers":True,"native_cuda_executed":False}),flush=True)
if __name__=="__main__":main()
