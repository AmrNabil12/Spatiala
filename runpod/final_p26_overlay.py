"""Final lightweight CPU-qualified overlay; inherit P21-P22 native extension."""
from pathlib import Path
import os,sys,shutil
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"tools"))
sys.path.insert(0,"/app")
from memory_only import patched_decoder
from inference_runtime_patch import patch_decoder
from terminal_coords_cpu_candidate import patch as terminal_patch
from residual_cpu_candidate import patch as residual_patch
from kv_storage_cpu_candidate import patch as cache_patch
from qualified_fast_load import patch as fast_load_patch
from verified_blob_receipt import patch_loader as receipt_loader
BASE="ac0bdca234e43d4d480da4b273a2b0760f022790"

def main():
    if os.environ.get("SPATIALA_REVISION")!=BASE:raise RuntimeError("unexpected inherited image revision")
    src=HERE/"source"
    app=Path("/app")
    decoder=Path("/opt/TRELLIS.2/trellis2/models/sc_vaes/sparse_unet_vae.py")
    expected=terminal_patch(patch_decoder(patched_decoder((src/"sparse_unet_vae.py").read_text())))
    if decoder.read_text()!=expected:raise RuntimeError("inherited decoder differs")
    loader=app/"verified_weight_loader.py"
    if loader.read_text()!=receipt_loader((src/"verified_weight_loader.py").read_text()):
        raise RuntimeError("inherited verified loader differs")
    cache=app/"inference_cpu_candidates.py"
    expected=(src/"inference_cpu_candidates.py").read_text()
    anchor='        scope["entries"].clear()\n'
    if expected.count(anchor)!=1:raise RuntimeError("cache logging anchor")
    expected=expected.replace(anchor,'''        import logging
        logging.getLogger(__name__).info("Cross KV cache: hits=%d misses=%d accounted_bytes=%d limit=%d",
            scope["hits"],scope["misses"],scope["bytes"],scope["limit"])
'''+anchor,1)
    if cache.read_text()!=expected:raise RuntimeError("inherited sampling cache differs")
    queue=app/"queue_handler.py";s=queue.read_text()
    anchor='"SPATIALA_WEIGHT_RECEIPT_REUSE")'
    if s.count(anchor)!=1:raise RuntimeError("inherited timing flags differ")
    planned={
        decoder:residual_patch(decoder.read_text()),
        loader:fast_load_patch(loader.read_text()),
        cache:cache_patch(cache.read_text()),
        queue:s.replace(anchor,anchor[:-1]+', "SPATIALA_QUALIFIED_FAST_LOAD", "SPATIALA_DEFER_RESIDUAL", "SPATIALA_KV_UNIQUE_STORAGE")',1)}
    for p,s in planned.items():compile(s,str(p),"exec")
    for p,s in planned.items():p.write_text(s)
    candidate=(HERE/"tools/residual_cpu_candidate.py").read_text()
    # Log only large deferred residuals; metadata queries do not synchronize CUDA.
    anchor="def residual_add(block,h,x):\n    a,b=h.feats,x.feats\n"
    if candidate.count(anchor)!=1:raise RuntimeError("residual instrumentation anchor")
    candidate=candidate.replace(anchor,anchor+'''    import os
    if a.is_cuda and b.numel()*b.element_size()>=512*1024**2 and os.getenv("SPATIALA_PERF_TIMING")=="1":
        import logging
        logging.getLogger(__name__).info("P24 deferred residual bytes=%d; no expanded residual CPU roundtrip",b.numel()*b.element_size())
''',1)
    compile(candidate,"residual_cpu_candidate.py","exec")
    (app/"residual_cpu_candidate.py").write_text(candidate)
    print("P21-P26 overlay verified: qualified fast load, deferred residual, storage-aware KV cache; P21 native UV and custom padding inherited",flush=True)
if __name__=="__main__":main()
