# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04 AS native-deps

ARG MAX_JOBS=4

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:${PATH} \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0" \
    MAX_JOBS=${MAX_JOBS}

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-dev \
    python3-pip \
    git \
    git-lfs \
    wget \
    curl \
    ca-certificates \
    build-essential \
    ninja-build \
    cmake \
    pkg-config \
    libjpeg-dev \
    libpng-dev \
    zlib1g-dev \
    libgl1 \
    libglib2.0-0 \
    libegl1-mesa-dev \
    libgles2-mesa-dev \
    libgomp1 \
    ffmpeg \
    openssh-server \
    && mkdir -p /run/sshd \
    && git lfs install \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python && \
    python -m pip install --upgrade pip setuptools wheel packaging ninja

# The CUDA 12.8 wheels include native Blackwell (sm_120) support.
RUN pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

# Install core Python & FastAPI dependencies
# transformers is pinned to >=4.56.0,<5.0.0: DINOv3ViTModel requires >=4.56.0 while briaai/RMBG-2.0 breaks on >=5.0.0
RUN pip install \
    imageio \
    imageio-ffmpeg \
    tqdm \
    easydict \
    opencv-python-headless \
    trimesh \
    "transformers>=4.56.0,<5.0.0" \
    pandas \
    lpips \
    zstandard \
    kornia \
    timm \
    einops \
    scipy \
    safetensors \
    huggingface-hub \
    hf_transfer \
    pillow \
    fastapi \
    "uvicorn[standard]" \
    python-multipart \
    pydantic && \
    pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8

# Install a FlashAttention wheel matching PyTorch's C++11 ABI and verify both GPU targets.
RUN ABI=$(python -c "import torch; print('TRUE' if torch.compiled_with_cxx11_abi() else 'FALSE')") && \
    pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.7cxx11abi${ABI}-cp310-cp310-linux_x86_64.whl" && \
    python -c "import torch, flash_attn; assert {'sm_86', 'sm_120'} <= set(torch._C._cuda_getArchFlags().split())" && \
    FLASH_ATTN_SO=$(python -c "from importlib.util import find_spec; print(find_spec('flash_attn_2_cuda').origin)") && \
    cuobjdump --list-elf "$FLASH_ATTN_SO" | grep -q 'sm_120'

# Compile & install CUDA extensions in cached layers
RUN git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/nvdiffrast && \
    pip install /tmp/nvdiffrast --no-build-isolation && \
    rm -rf /tmp/nvdiffrast

# nvdiffrec links against -lcuda; expose CUDA stubs only during this build layer
RUN git clone -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/nvdiffrec && \
    LIBRARY_PATH="/usr/local/cuda/lib64/stubs:${LIBRARY_PATH:-}" pip install /tmp/nvdiffrec --no-build-isolation && \
    rm -rf /tmp/nvdiffrec

ARG CAVITY_DIAGNOSTIC=0
COPY runpod/cavity_host.inc /tmp/cavity_host.inc
RUN git clone --recursive https://github.com/JeffreyXiang/CuMesh.git /tmp/CuMesh && \
    if [ "$CAVITY_DIAGNOSTIC" = 1 ]; then \
        git -C /tmp/CuMesh checkout 12289e1062f0603f2f0d0771b02e1395d247f26f && \
        git -C /tmp/CuMesh submodule update --init --recursive && \
        sed -i '/\.def("read",/r /tmp/cavity_host.inc' /tmp/CuMesh/src/ext.cpp && \
        grep -q spatiala_host_rows /tmp/CuMesh/src/ext.cpp; \
    fi && \
    pip install /tmp/CuMesh --no-build-isolation && \
    rm -rf /tmp/CuMesh

# Preserve native arithmetic and release two completed workspace tensors before
# valid_signal allocations. Pin the inspected dependency source; do not switch
# to the alternate inference-only convolution path.
COPY runpod/flex_gemm_workspace.py /tmp/flex_gemm_workspace.py
RUN git clone --recursive https://github.com/JeffreyXiang/FlexGEMM.git /tmp/FlexGEMM && \
    git -C /tmp/FlexGEMM checkout 6dd94a859c26ee8246888502eada3dd8ad85532e && \
    git -C /tmp/FlexGEMM submodule update --init --recursive && \
    python /tmp/flex_gemm_workspace.py /tmp/FlexGEMM/flex_gemm/kernels/cuda/spconv/migemm_neighmap_pp.cu && \
    pip install /tmp/FlexGEMM --no-build-isolation && \
    rm -rf /tmp/FlexGEMM /tmp/flex_gemm_workspace.py

# Compile o-voxel independently of TRELLIS Python and material-patch changes.
# CuMesh/FlexGEMM and the other requirements are already installed above.
COPY o-voxel /tmp/o-voxel
RUN pip install plyfile && \
    pip install /tmp/o-voxel --no-build-isolation --no-deps && \
    rm -rf /tmp/o-voxel

# CPU-safe sanity check (avoid importing CUDA-initializing extensions at build time)
RUN python -c "import fastapi, uvicorn, trimesh, cv2, PIL; from transformers import DINOv3ViTModel; from importlib.util import find_spec; from pathlib import Path; assert Path(find_spec('o_voxel').origin).parent == Path('/usr/local/lib/python3.10/dist-packages/o_voxel')"

# Install the pinned runtime over the cached CUDA dependencies.
FROM native-deps AS runtime
COPY --link trellis2 /opt/TRELLIS.2/trellis2
COPY --link o-voxel/o_voxel/ /usr/local/lib/python3.10/dist-packages/o_voxel/
COPY --link LICENSE THIRD_PARTY_NOTICES.md /opt/TRELLIS.2/

WORKDIR /app
RUN pip install --no-cache-dir runpod==1.12.0
COPY --link pipeline/job_protocol.py /app/
COPY --link runpod/queue_handler.py runpod/artifact_store.py runpod/gpu_policy.py runpod/device_memory.py /app/
COPY --link runpod/mesh_workspace.py /app/
RUN python /app/mesh_workspace.py /usr/local/lib/python3.10/dist-packages/o_voxel/convert/flexible_dual_grid.py
# The FP32 input cast has reached its last use before the output cast in LayerNorm32.
COPY --link runpod/layernorm-workspace.patch /app/
RUN cd /opt/TRELLIS.2 && \
    echo "f89c40abf3356f7b06fc85f0498cd77eefb677a0e0d370a43d14a735f4c40172  trellis2/modules/norm.py" | sha256sum -c - && \
    git apply /app/layernorm-workspace.patch
COPY --link runpod/cumesh-cache.patch /app/
RUN cd /opt/TRELLIS.2 && \
    echo "e2addfca672354284b23d1541a8f49228d5a727d49220fcb8512cca2cdd38ce9  trellis2/pipelines/trellis2_image_to_3d.py" | sha256sum -c - && \
    git apply /app/cumesh-cache.patch
COPY --link runpod/memory_only.py /app/
RUN python /app/memory_only.py /opt/TRELLIS.2/trellis2/pipelines/trellis2_image_to_3d.py /opt/TRELLIS.2/trellis2/models/sc_vaes/sparse_unet_vae.py
COPY --link runpod/material_support.py runpod/texture_padding.py runpod/texture-padding.patch /app/
RUN cd /usr/local/lib/python3.10/dist-packages && \
    echo "ef51a1ba0f2748ffb4c265b47d382cee956f23c6a52d0f3587e6d8beccb7e54a  o_voxel/postprocess.py" | sha256sum -c - && \
    cp o_voxel/postprocess.py o_voxel/postprocess_upstream.py && \
    git apply --unidiff-zero /app/texture-padding.patch
COPY --link runpod/geometry_depth.cpp runpod/geometry_depth.py runpod/dual_grid_roi.py /app/
# Use a distinct library basename: Python prefers extension modules over .py.
# Exercise the exact flat runtime import before any image can be published.
RUN g++ -O3 -std=c++17 -shared -fPIC /app/geometry_depth.cpp -o /app/libgeometry_depth.so && \
    python -c "import geometry_depth; assert geometry_depth.__file__.endswith('geometry_depth.py'); assert geometry_depth.smoke_test(); import dual_grid_roi; assert dual_grid_roi.smoke_test()"
COPY --link runpod/cavity_probe.py runpod/cavity_depth.py runpod/cavity_upstream.py runpod/cavity_test3.py runpod/cavity_test7.py runpod/cavity_test7b.py runpod/cavity_test8.py runpod/cavity_test9.py runpod/edge_audit.py runpod/cavity_test10.py runpod/dc_ambiguity.py runpod/cavity_test11.py runpod/dc_components.py runpod/cavity_test13.py runpod/dc_neighborhoods.py runpod/cavity_test17b.py runpod/cavity_test22.py runpod/dc_census.py runpod/dc_selective.py runpod/cavity_test24.py runpod/motherboard.json /app/
RUN python -c "from cavity_depth import Config; Config.model_validate_json(open('motherboard.json').read())"
COPY --link runpod/decoder_evidence.py runpod/decoder_diagnostic_job.py /app/
RUN python -c "import decoder_evidence; assert decoder_evidence.smoke_test()"
COPY --link runpod/server.py runpod/memory_probe.py runpod/geometry_fingerprint.py runpod/repro_oom.py runpod/download_weights.py runpod/deployment_revision.py /app/
COPY --link runpod/cavity_test55.py /app/
COPY --link runpod/cavity_test58.py /app/
COPY --link runpod/cavity_test61.py /app/
COPY --link runpod/cavity_test64.py /app/
COPY --link runpod/cavity_test68.py /app/
COPY --link runpod/cavity_test73.py /app/
COPY --link runpod/cavity_test87.py /app/
COPY --link runpod/cavity_test102.py /app/
COPY --link runpod/cavity_test107.py /app/
COPY --link runpod/cavity_test114.py /app/
COPY --link runpod/cavity_test144.py /app/
COPY --link runpod/encoder144.py /app/
COPY --link runpod/cavity_test150.py /app/
COPY --link runpod/encoder150.py /app/
COPY --link runpod/cavity_test156.py /app/
COPY --link runpod/cavity_test161.py /app/
COPY --link runpod/cavity_test166.py /app/
COPY --link runpod/cavity_test255.py /app/
COPY --link runpod/cavity_test341.py /app/
# .gitattributes and the startup-script test guarantee LF line endings. Setting
# the mode during COPY avoids a RUN that would materialize the large base image.
COPY --link --chmod=755 runpod/start.sh /app/start.sh

ARG SPATIALA_REVISION=unknown
ENV SPATIALA_REVISION=${SPATIALA_REVISION} \
    PYTHONPATH=/opt/TRELLIS.2:/app \
    OPENCV_IO_ENABLE_OPENEXR=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8 \
    FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    TRELLIS2_MODEL_ID=microsoft/TRELLIS.2-4B \
    SPATIALA_WORKER_MODE=queue

CMD ["/app/start.sh"]
