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

RUN git clone --recursive https://github.com/JeffreyXiang/CuMesh.git /tmp/CuMesh && \
    pip install /tmp/CuMesh --no-build-isolation && \
    rm -rf /tmp/CuMesh

RUN git clone --recursive https://github.com/JeffreyXiang/FlexGEMM.git /tmp/FlexGEMM && \
    pip install /tmp/FlexGEMM --no-build-isolation && \
    rm -rf /tmp/FlexGEMM

# Compile o-voxel independently of TRELLIS Python and material-patch changes.
# CuMesh/FlexGEMM and the other requirements are already installed above.
COPY o-voxel /tmp/o-voxel
RUN pip install plyfile && \
    pip install /tmp/o-voxel --no-build-isolation --no-deps && \
    rm -rf /tmp/o-voxel

# CPU-safe sanity check (avoid importing CUDA-initializing extensions at build time)
RUN python -c "import fastapi, uvicorn, trimesh, cv2, PIL; from transformers import DINOv3ViTModel; from importlib.util import find_spec; from pathlib import Path; assert Path(find_spec('o_voxel').origin).parent == Path('/usr/local/lib/python3.10/dist-packages/o_voxel')"

# Correct CuMesh separately so its patch does not invalidate the already built
# FlexGEMM, FlashAttention, renderer, and o-voxel native dependency caches.
FROM native-deps AS corrected-native-deps
ARG CUMESH_REVISION=12289e1062f0603f2f0d0771b02e1395d247f26f
COPY --link runpod/cumesh-correctness.patch runpod/check_cumesh_native.py /tmp/native-corrections/
RUN git clone https://github.com/JeffreyXiang/CuMesh.git /tmp/CuMesh && \
    git -C /tmp/CuMesh checkout --detach "${CUMESH_REVISION}" && \
    git -C /tmp/CuMesh submodule update --init --recursive && \
    git -C /tmp/CuMesh apply --check /tmp/native-corrections/cumesh-correctness.patch && \
    git -C /tmp/CuMesh apply /tmp/native-corrections/cumesh-correctness.patch && \
    python /tmp/native-corrections/check_cumesh_native.py --source /tmp/CuMesh --host-only && \
    pip install /tmp/CuMesh --force-reinstall --no-deps --no-build-isolation && \
    rm -rf /tmp/CuMesh /tmp/native-corrections

# Patch Python source in a small stage, without pulling the CUDA filesystem.
FROM alpine:3.22 AS patched-source
RUN apk add --no-cache git
WORKDIR /source
COPY --link trellis2 /source/trellis2
COPY --link o-voxel/o_voxel /source/o-voxel/o_voxel
COPY --link runpod/material-sampling.patch /tmp/material-sampling.patch
RUN git -C /source apply /tmp/material-sampling.patch

FROM corrected-native-deps AS runtime
# The compiled _C extension remains in the installed package. Overlay only its
# Python source, including the material-baking patch maintained in this repo.
COPY --link --from=patched-source /source/trellis2 /opt/TRELLIS.2/trellis2
COPY --link --from=patched-source /source/o-voxel/o_voxel/ /usr/local/lib/python3.10/dist-packages/o_voxel/
COPY --link LICENSE THIRD_PARTY_NOTICES.md /opt/TRELLIS.2/

WORKDIR /app
COPY --link runpod/server.py runpod/material_baking.py runpod/material_source.py runpod/download_weights.py runpod/deployment_revision.py /app/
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
    PORT=8000 \
    PORT_HEALTH=8000

EXPOSE 8000

CMD ["/app/start.sh"]
