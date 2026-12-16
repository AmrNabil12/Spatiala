#!/usr/bin/env bash
set -euo pipefail

# Verify the requested commit before starting services or loading model weights.
python "$(dirname "${BASH_SOURCE[0]}")/deployment_revision.py"

# Enable RunPod SSH access when PUBLIC_KEY is injected
if [[ -n "${PUBLIC_KEY:-}" ]] && [[ -x /usr/sbin/sshd ]]; then
    mkdir -p /root/.ssh /run/sshd
    chmod 700 /root/.ssh
    printf '%s\n' "${PUBLIC_KEY}" >> /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
    /usr/sbin/sshd || echo "Warning: failed to start sshd" >&2
fi

# Queue transport is explicit: durable S3 by default, experimental stream on opt-in.
if [[ "${SPATIALA_WORKER_MODE:-queue}" != queue ]]; then
    echo "Only queue execution is supported by this image" >&2
    exit 1
fi
export SPATIALA_WORKER_MODE=queue
STORAGE_ROOT=/runpod-volume
export SPATIALA_TRANSPORT="${SPATIALA_TRANSPORT:-runpod_queue_s3}"
python -c 'import torch; from gpu_policy import validate_cuda; print(validate_cuda(torch))'
if [[ "$SPATIALA_TRANSPORT" == runpod_queue_stream || "$SPATIALA_TRANSPORT" == runpod_queue_drive ]]; then
    mountpoint -q "$STORAGE_ROOT" || { echo "Global Volume mount required" >&2; exit 1; }
    export SPATIALA_STREAM_WORKDIR=/opt/spatiala-runtime/jobs
    export HF_HOME=/opt/spatiala-runtime/hf
    export HF_HUB_CACHE="$HF_HOME/hub"
    GPU_CACHE_KEY=$(python -c 'import hashlib, torch; p=torch.cuda.get_device_properties(0); print(hashlib.sha256(repr((p.name,p.major,p.minor,p.multi_processor_count,p.total_memory,torch.__version__,torch.version.cuda)).encode()).hexdigest()[:24])')
    CACHE_ROOT="/opt/spatiala-runtime/cache/$GPU_CACHE_KEY"
    export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
    export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$CACHE_ROOT/flex_gemm_autotune_cache.json"
    mkdir -p "$SPATIALA_STREAM_WORKDIR" "$HF_HUB_CACHE" "$CACHE_ROOT"
elif [[ "$SPATIALA_TRANSPORT" == runpod_queue_s3 ]]; then
    python -c 'from artifact_store import ArtifactStore; import os; ArtifactStore(quota_bytes=int(os.environ["SPATIALA_VOLUME_QUOTA_BYTES"])).headroom()'
    export HF_HOME="${HF_HOME:-${STORAGE_ROOT}/hf_cache}"
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${STORAGE_ROOT}/triton_cache}"
    export FLEX_GEMM_AUTOTUNE_CACHE_PATH="${FLEX_GEMM_AUTOTUNE_CACHE_PATH:-${STORAGE_ROOT}/flex_gemm_autotune_cache.json}"
else
    echo "Unsupported SPATIALA_TRANSPORT" >&2
    exit 1
fi

export FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE="${FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE:-1}"
mkdir -p "${HF_HOME}" "${TRITON_CACHE_DIR}"
echo "[start.sh] HF_HOME=${HF_HOME} TRITON_CACHE_DIR=${TRITON_CACHE_DIR}"
df -h / "${STORAGE_ROOT:-/}" 2>/dev/null || true
if [[ -n "${STORAGE_ROOT}" ]]; then
    ls -la "${STORAGE_ROOT}" 2>/dev/null || true
fi

if [[ -z "${HF_TOKEN:-}" ]] && [[ -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
    echo "WARNING: HF_TOKEN is not set." >&2
    echo "  microsoft/TRELLIS.2-4B is public, but its pipeline.json loads two gated models:" >&2
    echo "    - facebook/dinov3-vitl16-pretrain-lvd1689m (requires manual HF access approval)" >&2
    echo "    - briaai/RMBG-2.0 (requires HF access acceptance)" >&2
    echo "  If weights are not already cached in ${HF_HOME}, startup loading will fail without HF_TOKEN." >&2
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}"

exec python /app/queue_handler.py
