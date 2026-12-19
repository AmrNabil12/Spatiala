# Spatiala RunPod worker

The worker serves Microsoft's TRELLIS.2 generation pipeline. The Docker build copies the pinned runtime and applies worker overlays for memory use and GLB texture padding. Imported revisions are recorded in [third-party notices](../THIRD_PARTY_NOTICES.md).

## Configuration

Use a 48 GB queue for `1536_cascade` or any request with `texture_size=4096`. Use the separate 24 GB queue for `512`, `1024` and `1024_cascade` with smaller atlases. GPU capacity is checked on submission and processing. The image supports Blackwell with CUDA 12.8.

Set these values through RunPod's environment/secret configuration:

| Variable | Purpose |
|---|---|
| `HF_TOKEN` | Access to `facebook/dinov3-vitl16-pretrain-lvd1689m` and `briaai/RMBG-2.0`; accept their access terms first |
| `API_KEY` | Worker API bearer authentication; set it for a public endpoint |
| `commit_id` | Optional 7-40-character Git hash prefix expected in the pulled image; checked before services or model loading |
| `TRELLIS2_MODEL_ID` | Defaults to `microsoft/TRELLIS.2-4B` |
| `HF_HOME` | Weight cache; auto-detected under persistent storage |
| `TRELLIS2_JOBS_DIR` | Results and queue metadata; auto-detected under persistent storage |
| `SPATIALA_MEM_PROFILE` | Set to `1` for opt-in CUDA stage/memory diagnostics; off by default |
| `SPATIALA_1536_SPARSE_SDPA` | Defaults to `1`: use math SDPA only inside the 1536 sparse-structure sampler; `0` restores the previous native backend |
| `SPATIALA_MEMORY_ONLY` | Set to `1` on the qualified 48 GB endpoint to retain validated memory-only optimizations |
| `SPATIALA_MEM_DIR` | Optional persistent parent directory for diagnostic profiles |

Mount the same persistent storage at `/runpod-volume` on both queues. The local client uses `SPATIALA_RUNPOD_ENDPOINT_ID` for standard and `SPATIALA_RUNPOD_1536_ENDPOINT_ID` for 1536 or 4096-texture requests, with `RUNPOD_API_KEY` or route-specific keys. See [two-queue deployment](two-queue-deployment.md) for the current queue/S3 contract. The HTTP routes described below are legacy test interfaces, not the deployed queue transport.

## API

- `GET /ping`: liveness during loading and inference.
- `GET /health`: model state, GPU capacity and queue information.
- `POST /jobs`: image plus generation parameters; reuse `Idempotency-Key` for submission retries.
- `GET /jobs/{job_id}`: job progress.
- `GET /jobs/{job_id}/glb`: completed GLB download.
- `POST /generate`: synchronous generation, for clients with a sufficiently long HTTP timeout.

## Build and rollout

Production uses `Dockerfile.production` on the pinned, GPU-qualified P42 image. Keep the P41/P42 sources and native build inputs for reproducibility. The production overlay checks the inherited profile and texture sources before installing the defaults. The general full build uses `Dockerfile`.

Build the production overlay from the repository root with access to the pinned image.

```sh
docker build -f runpod/Dockerfile.production --build-arg SPATIALA_REVISION="$(git rev-parse HEAD)" -t spatiala-trellis2 .
```

Push relevant changes to Spatiala's `main` branch or manually run [the workflow](../.github/workflows/build-runpod-image.yml). It runs CPU tests and publishes `ghcr.io/amrnabil12/spatiala-trellis2:latest` plus `:sha-<full-commit-sha>`. The workflow publishes only; deployment remains a separate RunPod action.

To update future builds through an environment variable, set the endpoint's Container Image once to `ghcr.io/amrnabil12/spatiala-trellis2:latest`. After each successful image publication, set `commit_id` to that build's short hash (at least 7 hexadecimal characters) or full 40-character Git SHA and save/redeploy the endpoint. The workflow summary prints the short value and the complete image revision. RunPod uses rolling releases for endpoint configuration changes; replacement workers pull the configured image. Startup verifies the prefix against the image's full embedded `SPATIALA_REVISION` before any services or model weights load. A stale image or mistyped prefix produces a clear error with the expected/actual revisions. Logs and `/health` retain the full image hash. Prefix matching checks the pulled image; it does not establish uniqueness across Git history, so use all 40 characters for an exact comparison. `COMMIT_ID` and `commit_ID` are accepted aliases; compatible prefixes use the longest check and conflicting values are rejected.

`commit_id` is a version check on the pulled image, not image-tag interpolation or a Git checkout inside the container. It cannot select an older image while `:latest` points at a newer commit. Use the explicit `:sha-<full-commit-sha>` Container Image for rollback or strict artifact selection. See [RunPod rolling releases](https://docs.runpod.io/serverless/endpoints/rolling-releases) for worker replacement and image caching behavior.

## Upstream processing

The retained runtime matches Microsoft revision `75fbf0183001ed9876c8dbb35de6b68552ee08bd`. CI verifies all 109 retained runtime files against that revision using `tests/upstream_runtime_hashes.json`.

The server invokes `pipeline.run()` with the requested pipeline type, seed and preprocessing setting. Upload decoding preserves image dimensions; resizing is handled by upstream preprocessing. All routes retain the upstream adaptive token budget. A 1536 cascade request may decode at 1536, 1408 or a lower upstream-selected grid; the actual decoded resolution is logged. The 1536 route requires a 48 GB GPU and enables material recovery regardless of the decoded grid.

Geometry follows Microsoft's decoder cleanup, the example's `mesh.simplify(16_777_216)`, and upstream `o_voxel.postprocess.to_glb()` with the requested texture size, face target and remesh parameters. After texture projection and sampling, the exporter fills empty atlas pixels from a nearby covered texel. All PBR channels share the same donor. This keeps filtering at UV seams from blending in colors produced by Telea inpainting. The rasterization mask determines coverage, including for black or transparent samples. For requests using `1536_cascade`, including adaptive reductions, the worker also checks sparse interpolation weights at covered samples. A miss retries the displayed surface position, then searches for a decoded voxel center within four voxels. For residual misses the worker streams the decoded voxel centers in tiles and takes the closest donor to either surface position. The log records their count, the maximum extrapolation distance in voxel units and examples of selected donors.

The 1536 material-support path uses the decoded field and explicit interpolation support. It does not classify samples by color or apply character-specific masks. The former separate surface BVHs, opacity reweighting, LayerNorm batching and local CuMesh geometry corrections remain removed. The CUDA 12.8/Blackwell-compatible toolchain, GPU routing/capacity checks, API authentication, queues, storage, atomic downloads and deployment revision checks remain serving infrastructure.

## Diagnostics

Enable `SPATIALA_MEM_PROFILE=1` only when collecting worker memory profiles. On a dedicated worker, run `python /app/repro_oom.py --help` for offline replay options. Queue diagnostics and their shared geometry, texture and memory helpers are part of the worker. The old benchmark reports and experimental images remain available in Git history at `e38574b`.
