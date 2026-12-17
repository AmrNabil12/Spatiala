"""Production worker defaults, selected once before importing inference modules.

Keep native flag ABI (getenv in C++ and existing Python stage controller).
Operators configure credentials/transport and optionally pin a GPU tier or
revision; internal optimization switches are not endpoint settings.
"""
import os
import shlex
import sys
import shutil
from pathlib import Path
import importlib.metadata

COMMON_ON = """
SPATIALA_MEMORY_ONLY SPATIALA_PERF_TIMING SPATIALA_REUSE_COND_RESIDENCY
SPATIALA_FINAL_ONLY_SAMPLING SPATIALA_C2S_INDEX_REUSE SPATIALA_SPARSE_BATCH_BROADCAST
SPATIALA_CROSS_KV_CACHE SPATIALA_FINAL_EULER_ONLY SPATIALA_HYDRATE_REUSE_BUFFER
P4_WAKE_ONE P4_SAFE_QUEUE SPATIALA_FLEXGEMM_FORWARD_ONLY
SPATIALA_VERIFIED_META_LOAD SPATIALA_REUSE_QKV_STORAGE SPATIALA_FLASH_METADATA_REUSE
SPATIALA_TERMINAL_COORDS_ONLY P21_GRID_REUSE P21_CHART_WAKE_ALL
P21_TRACE_SLOW_CHARTS SPATIALA_WEIGHT_RECEIPT_REUSE SPATIALA_QUALIFIED_FAST_LOAD
SPATIALA_KV_UNIQUE_STORAGE SPATIALA_C2S_COMPACT_GATHER SPATIALA_SIMPLIFY_COMPACTION
SPATIALA_HYDRATE_WATCHDOG SPATIALA_FLEX_LOOP_HOIST SPATIALA_DECODER_PRIVATE_SILU
SPATIALA_DECODER_CHUNKED_NORM SPATIALA_FLEX_NEIGHBOR_SPECIALIZE
SPATIALA_PRODUCTION_DEFAULTS
""".split()
COMMON_OFF = """
SPATIALA_1536_LR_SDPA_EFFICIENT_BF16 SPATIALA_1536_HR_SDPA_MATH
SPATIALA_1536_HR_SDPA_HYBRID SPATIALA_PACKED_COORD_UNIQUE
SPATIALA_TEXTURE_DECODER_PRECISION SPATIALA_RMS_PRIVATE_BUFFER
SPATIALA_RASTER_REUSE_BUFFER SPATIALA_BAKE_SINGLE_TRANSFER P32_BOUNDARY_FRONTIER
SPATIALA_FUSED_TRANSFORMER_POINTWISE SPATIALA_ROPE_PRIVATE_BUFFER
SPATIALA_NORMALIZED_KV_CACHE SPATIALA_VANILLA_EXPORT SPATIALA_RELEASE_UPSAMPLE_CACHE
""".split()
# These are optional diagnostic/operator knobs. The accepted run used 0,
# except timing (above). Leave explicit diagnostics available for support.
OPTIONAL = {key:"0" for key in """
SPATIALA_GLOBAL_CACHE_SEED SPATIALA_MEM_PROFILE SPATIALA_STAGE_GEOMETRY
SPATIALA_GEOMETRY_TRACE SPATIALA_GEOMETRY_DEPTH SPATIALA_DUAL_GRID_ROI
SPATIALA_MATERIAL_TRACE SPATIALA_TEXTURE_REPLAY_CAPTURE
""".split()}
OPTIONAL.update(SPATIALA_TRANSPORT="runpod_queue_drive",SPATIALA_WORKER_MODE="queue")

def settings(tier):
    if tier not in (24,48):
        raise ValueError("Only 24GB and 48GB queues are supported")
    high=tier==48
    out={k:"1" for k in COMMON_ON}
    out.update({k:"0" for k in COMMON_OFF})
    out.update(SPATIALA_GPU_TIER=str(tier),
        # The GPU policy separately checks tier and texture size per request.
        # Lower-resolution 4096 requests still route to the 48GB queue.
        SPATIALA_QUALIFIED_PIPELINES="512,1024,1024_cascade,1536_cascade" if high else "512,1024,1024_cascade",
        SPATIALA_P41_BEST_STAGES="1" if high else "0",
        SPATIALA_P42_LOWER_STAGES="1",
        SPATIALA_1536_SPARSE_SDPA="1" if high else "0",
        SPATIALA_1536_LR_SDPA_MATH="1" if high else "0",
        SPATIALA_DEFER_RESIDUAL="1" if high else "0",
        SPATIALA_CROSS_KV_CACHE_MIB="128" if high else "64",
        SPATIALA_GLOBAL_HYDRATE_WORKERS="8",
        SPATIALA_WEIGHT_LOAD_THREADS="original",
        SPATIALA_TEXTURE_ATTN_MODE="native",
        P4_SCHED_POLICY="top",P4_PACK_MODE="combined")
    return out

def effective_settings(tier,environment):
    # Core execution defaults are authoritative, so stale experiment flags
    # cannot silently select a different numerical path.
    out=dict(OPTIONAL)
    out.update({k:environment[k] for k in OPTIONAL if k in environment})
    out.update(settings(tier))
    return out

def native_plan(tier,capability):
    if capability not in ((8,6),(8,9),(12,0)):
        raise ValueError("Production image supports SM86, SM89 and SM120")
    # P41 Ada binaries are the actual ones used in the accepted 48GB run.
    # On other compiled architectures use the P42 multiarch binaries.
    return "p41-ada" if tier==48 and capability==(8,9) else "p42-multiarch"

def select_native(tier,capability):
    selected=native_plan(tier,capability)
    if selected=="p41-ada":
        for dist,pkg,glob in (("cumesh","cumesh","_C*.so"),
                              ("flex_gemm","flex_gemm/kernels","cuda*.so")):
            src=list((Path("/app/p42-native-ada-backup")/pkg).glob(glob))
            dest=list(Path(importlib.metadata.distribution(dist).locate_file(pkg)).glob(glob))
            if len(src)!=1 or len(dest)!=1 or src[0].name!=dest[0].name:
                raise RuntimeError("P41 native binary backup mismatch: "+pkg)
            tmp=dest[0].with_name(dest[0].name+".production-tmp")
            shutil.copy2(src[0],tmp)
            os.replace(tmp,dest[0])
    print("[production] native profile="+selected,file=sys.stderr,flush=True)

def main():
    import torch
    from gpu_policy import validate_cuda
    gpu=validate_cuda(torch)
    tier=gpu["tier"]
    select_native(tier,torch.cuda.get_device_capability(0))
    # Never print credentials. All values are from a fixed allowlist, shell
    # quoted. GPU tier validation checks any explicitly configured tier.
    values=effective_settings(tier,os.environ)
    print("unset SPATIALA_TEXTURE_NOISE_SEED")
    for key,value in sorted(values.items()):
        print("export "+key+"="+shlex.quote(value))
    print("[production] tier="+str(tier)+" default stage profiles active",file=sys.stderr,flush=True)
if __name__=="__main__":main()
