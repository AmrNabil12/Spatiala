"""P41 reference selection plus opt-in P42 lower-tier stage profiles."""
import os,logging
from contextlib import contextmanager,ExitStack
from contextvars import ContextVar
from functools import wraps
from unittest.mock import patch
LOG=logging.getLogger(__name__)
SINK=ContextVar("p41_timing_sink",default=None)
SAMPLING_NEW=("SPATIALA_RMS_PRIVATE_BUFFER","SPATIALA_FUSED_TRANSFORMER_POINTWISE","SPATIALA_ROPE_PRIVATE_BUFFER","SPATIALA_NORMALIZED_KV_CACHE")
DECODER_NEW=("SPATIALA_C2S_COMPACT_GATHER","SPATIALA_DECODER_PRIVATE_SILU","SPATIALA_DECODER_CHUNKED_NORM","SPATIALA_FLEX_LOOP_HOIST","SPATIALA_FLEX_NEIGHBOR_SPECIALIZE")
P26_INFERENCE=("SPATIALA_REUSE_QKV_STORAGE","SPATIALA_FLASH_METADATA_REUSE","SPATIALA_FLEXGEMM_FORWARD_ONLY","SPATIALA_TERMINAL_COORDS_ONLY","SPATIALA_DEFER_RESIDUAL","SPATIALA_KV_UNIQUE_STORAGE")
BASE={"SPATIALA_C2S_INDEX_REUSE":"1","SPATIALA_SPARSE_BATCH_BROADCAST":"1","SPATIALA_CROSS_KV_CACHE":"1","SPATIALA_CROSS_KV_CACHE_MIB":"128","SPATIALA_FINAL_EULER_ONLY":"1"}
P26=dict(BASE,**{k:"1" for k in P26_INFERENCE},**{k:"0" for k in SAMPLING_NEW+DECODER_NEW},SPATIALA_SIMPLIFY_COMPACTION="0")
P4=dict(P26,**{k:"0" for k in P26_INFERENCE})
P39=dict(P26,**{k:"1" for k in SAMPLING_NEW+DECODER_NEW},SPATIALA_SIMPLIFY_COMPACTION="1")
EXPORT={"SPATIALA_RASTER_REUSE_BUFFER":"0","SPATIALA_BAKE_SINGLE_TRANSFER":"0","P32_BOUNDARY_FRONTIER":"0","SPATIALA_SIMPLIFY_COMPACTION":"0","SPATIALA_VANILLA_EXPORT":"0","P4_WAKE_ONE":"1","P4_SAFE_QUEUE":"1","P4_SCHED_POLICY":"top","P4_PACK_MODE":"combined","P21_GRID_REUSE":"1","P21_CHART_WAKE_ALL":"1"}
PROFILES={"sample_sparse_structure":("P26",P26),"sample_shape_slat_cascade":("P26",P26),"sample_tex_slat":("P4-P10",P4),"decode_shape_slat":("P27-P39",P39),"decode_tex_slat":("P27-P39",P39),"simplifying_mesh":("P27-P39",{"SPATIALA_SIMPLIFY_COMPACTION":"1"}),"exporter":("P4-P10 exporter / P26 UV",EXPORT)}
LOWER_PIPELINES=("512","1024","1024_cascade")
# Retain the P41 memory-reducing paths but reserve less retained KV storage.
# Use the original residual offload instead of P24 deferred residency on 24GB.
LOWER_SHAPE=dict(P26,SPATIALA_CROSS_KV_CACHE_MIB="64",SPATIALA_DEFER_RESIDUAL="0")
LOWER_TEXTURE=dict(P4,SPATIALA_CROSS_KV_CACHE_MIB="64",SPATIALA_REUSE_QKV_STORAGE="1",
                   SPATIALA_FLEXGEMM_FORWARD_ONLY="1")
LOWER_DECODE=dict(P39,SPATIALA_CROSS_KV_CACHE_MIB="64",SPATIALA_DEFER_RESIDUAL="0",
                  **{k:"0" for k in SAMPLING_NEW})
LOWER_PROFILES={
    "sample_sparse_structure":("P42 / P26 lower-tier",LOWER_SHAPE),
    "sample_shape_slat":("P42 / P26 lower-tier",LOWER_SHAPE),
    "sample_shape_slat_cascade":("P42 / P26 lower-tier",LOWER_SHAPE),
    "sample_tex_slat":("P42 / P4-P10 lower-tier",LOWER_TEXTURE),
    "decode_shape_slat":("P42 / P39 lower-tier",LOWER_DECODE),
    "decode_tex_slat":("P42 / P39 lower-tier",LOWER_DECODE),
    "simplifying_mesh":PROFILES["simplifying_mesh"],
    "exporter":PROFILES["exporter"],
}
def lower_enabled(pipeline_type):
    return (os.getenv("SPATIALA_P42_LOWER_STAGES")=="1"
            and os.getenv("SPATIALA_GPU_TIER")=="24" and pipeline_type in LOWER_PIPELINES)
def enabled(pipeline_type):
    return lower_enabled(pipeline_type) or (os.getenv("SPATIALA_P41_BEST_STAGES")=="1" and pipeline_type=="1536_cascade")
@contextmanager
def capture(sink):
    sink.p41_profiles=[]
    token=SINK.set(sink)
    try:yield
    finally:SINK.reset(token)
@contextmanager
def span(name):
    sink=SINK.get()
    if sink is None:yield
    else:
        with sink.span("P41."+name):yield
def timed(name,fn,*a,**kw):
    with span(name):return fn(*a,**kw)
@contextmanager
def stage(pipeline_type,name):
    if not enabled(pipeline_type):
        yield;return
    ref,flags=(LOWER_PROFILES if lower_enabled(pipeline_type) else PROFILES)[name]
    old={k:os.environ.get(k) for k in flags}
    os.environ.update(flags)
    try:
        sink=SINK.get()
        if sink is not None:sink.p41_profiles.append({"stage":name,"reference":ref,"flags":dict(flags)})
        LOG.info("P41 stage=%s reference=%s flags=%s",name,ref,flags)
        yield
    finally:
        for k,v in old.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v
@contextmanager
def pipeline_profiles(pipeline,pipeline_type):
    if not enabled(pipeline_type):
        yield;return
    with ExitStack() as stack:
        names=("sample_sparse_structure","sample_shape_slat_cascade","sample_tex_slat","decode_shape_slat","decode_tex_slat")
        if lower_enabled(pipeline_type):
            names=names+("sample_shape_slat",)
        for name in names:
            original=getattr(pipeline,name)
            def wrap(fn,key):
                @wraps(fn)
                def run(*a,**kw):
                    with stage(pipeline_type,key):return fn(*a,**kw)
                return run
            stack.enter_context(patch.object(pipeline,name,wrap(original,name)))
        yield
@contextmanager
def png_timing():
    if SINK.get() is None:
        yield;return
    from PIL import Image
    original=Image.Image.save
    @wraps(original)
    def save(*a,**kw):
        return timed("image_encode_save",original,*a,**kw)
    with patch.object(Image.Image,"save",save):yield
