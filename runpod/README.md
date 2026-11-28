# Spatiala RunPod worker

The worker wraps Microsoft's TRELLIS.2 pipeline and exporter. The Docker build uses `trellis2/` and `o-voxel/` from this repository and applies `runpod/material-sampling.patch`. Imported revisions are recorded in [third-party notices](../THIRD_PARTY_NOTICES.md).

## Configuration

Use a 96 GB GPU for `1536_cascade` and a separate 24 GB endpoint for `512`, `1024` and `1024_cascade`. GPU capacity is checked on submission and processing. The image supports Blackwell with CUDA 12.8.

Set these values through RunPod's environment/secret configuration:

| Variable | Purpose |
|---|---|
| `HF_TOKEN` | Access to `facebook/dinov3-vitl16-pretrain-lvd1689m` and `briaai/RMBG-2.0`; accept their access terms first |
| `API_KEY` | Worker API bearer authentication; set it for a public endpoint |
| `TRELLIS2_MODEL_ID` | Defaults to `microsoft/TRELLIS.2-4B` |
| `TRELLIS2_MAX_NUM_TOKENS` | Defaults to `81920`; upstream may reduce internal resolution above the budget |
| `HF_HOME` | Weight cache; auto-detected under persistent storage |
| `TRELLIS2_JOBS_DIR` | Results and queue metadata; auto-detected under persistent storage |

Mount storage at `/runpod-volume` or `/workspace` to preserve weights and results across restarts. The RunPod gateway can have separate authentication from the worker. The client uses `TRELLIS2_POD_URL`/`TRELLIS2_API_KEY` for the 24 GB endpoint and `TRELLIS2_1536_POD_URL`/`TRELLIS2_1536_API_KEY` for the 96 GB endpoint.

## API

- `GET /ping`: liveness during loading and inference.
- `GET /health`: model state, GPU capacity and queue information.
- `POST /jobs`: image plus generation parameters; reuse `Idempotency-Key` for submission retries.
- `GET /jobs/{job_id}`: job progress.
- `GET /jobs/{job_id}/glb`: completed GLB download.
- `POST /generate`: synchronous generation, for clients with a sufficiently long HTTP timeout.

## Build and rollout

From the repository root:

```sh
docker build -f runpod/Dockerfile -t spatiala-trellis2 .
```

Push relevant changes to Spatiala's `main` branch or manually run [the workflow](../.github/workflows/build-runpod-image.yml). It runs CPU tests and publishes `ghcr.io/amrnabil12/spatiala-trellis2:latest` plus `:sha-<full-commit-sha>`. The SHA tag identifies the tested source revision. In the RunPod template, select this new image name and the published tag; update `IMAGE_REV` if the template derives the tag from that variable. The workflow publishes only; deployment remains a separate RunPod action.

## Material export

The upstream exporter performs geometry reconstruction and texture projection. The material patch probes sparse-volume support for all-zero samples, retries unsupported samples on the displayed surface, and includes remaining misses in inpainting. It also releases decoder intermediates before CuMesh connectivity allocation.

`opaque_material.py` repairs locally inconsistent dark samples with low alpha on predominantly opaque surfaces. Donors must agree on color, lie nearby in 3D, and have compatible normals. The correction copies complete material samples and extends colors into UV margins. It uses material/surface evidence rather than character-specific regions. Generated dark markings with valid opaque values can remain; inspect worker recovery counts and actual outputs when testing.
