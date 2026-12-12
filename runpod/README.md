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

From the repository root:

```sh
docker build -f runpod/Dockerfile -t spatiala-trellis2 .
```

Push relevant changes to Spatiala's `main` branch or manually run [the workflow](../.github/workflows/build-runpod-image.yml). It runs CPU tests and publishes `ghcr.io/amrnabil12/spatiala-trellis2:latest` plus `:sha-<full-commit-sha>`. The workflow publishes only; deployment remains a separate RunPod action.

To update future builds through an environment variable, set the endpoint's Container Image once to `ghcr.io/amrnabil12/spatiala-trellis2:latest`. After each successful image publication, set `commit_id` to that build's short hash (at least 7 hexadecimal characters) or full 40-character Git SHA and save/redeploy the endpoint. The workflow summary prints the short value and the complete image revision. RunPod uses rolling releases for endpoint configuration changes; replacement workers pull the configured image. Startup verifies the prefix against the image's full embedded `SPATIALA_REVISION` before any services or model weights load. A stale image or mistyped prefix produces a clear error with the expected/actual revisions. Logs and `/health` retain the full image hash. Prefix matching checks the pulled image; it does not establish uniqueness across Git history, so use all 40 characters for an exact comparison. `COMMIT_ID` and `commit_ID` are accepted aliases; compatible prefixes use the longest check and conflicting values are rejected.

`commit_id` is a version check on the pulled image, not image-tag interpolation or a Git checkout inside the container. It cannot select an older image while `:latest` points at a newer commit. Use the explicit `:sha-<full-commit-sha>` Container Image for rollback or strict artifact selection. See [RunPod rolling releases](https://docs.runpod.io/serverless/endpoints/rolling-releases) for worker replacement and image caching behavior.

### Build speed

The first Spatiala build had no registry cache and took about 43 minutes. The previous repository also needed about 32 minutes for its last cold rebuild, while its cached builds took roughly 1â€“2Â½ minutes. A roughly five-minute turnaround is the target for routine cached edits, rather than a limit for every build.

The workflow imports Spatiala's `:buildcache` and the previous `trellis2-runpod:buildcache`, and exports all intermediate layers with `mode=max`. The latter is a fallback for matching layers; incompatible layers still rebuild. Builds sharing this image/cache are serialized and are not interrupted by newer commits while warming the cache.

The Dockerfile keeps native CUDA compilation in a cached dependency stage and copies the pinned Python runtime into the final image with `COPY --link`, then applies source-hash-checked memory and texture-padding overlays. Native CuMesh code is unchanged. Routine serving or Python-source changes reuse the native dependency cache; dependency/toolchain changes can require recompilation. Cache availability, CI queue time and registry transfers affect build duration.

Wait for publication before changing the RunPod image reference. A worker started before a build finishes can still pull the previous `latest`. Prefer the exact `:sha-<full-commit-sha>` tag for comparison runs. CI embeds that SHA as `SPATIALA_REVISION`; startup logs and `/health` expose it as `image_revision`. The `server_build` hash identifies only `server.py` and cannot identify changes to the decoder or exporter.

## Upstream processing

The retained runtime matches Microsoft revision `75fbf0183001ed9876c8dbb35de6b68552ee08bd`. CI verifies all 109 retained runtime files against that revision using `tests/upstream_runtime_hashes.json`.

The server invokes `pipeline.run()` with the requested pipeline type, seed and preprocessing setting. Upload decoding preserves image dimensions; resizing is handled by upstream preprocessing. All routes retain the upstream adaptive token budget. A 1536 cascade request may decode at 1536, 1408 or a lower upstream-selected grid; the actual decoded resolution is logged. The 1536 route requires a 48 GB GPU and enables material recovery regardless of the decoded grid.

Geometry follows Microsoft's decoder cleanup, the example's `mesh.simplify(16_777_216)`, and upstream `o_voxel.postprocess.to_glb()` with the requested texture size, face target and remesh parameters. After texture projection and sampling, the exporter fills empty atlas pixels from a nearby covered texel. All PBR channels share the same donor. This keeps filtering at UV seams from blending in colors produced by Telea inpainting. The rasterization mask determines coverage, including for black or transparent samples. For requests using `1536_cascade`, including adaptive reductions, the worker also checks sparse interpolation weights at covered samples. A miss retries the displayed surface position, then searches for a decoded voxel center within four voxels. For residual misses the worker streams the decoded voxel centers in tiles and takes the closest donor to either surface position. The log records their count, the maximum extrapolation distance in voxel units and examples of selected donors.

The 1536 material-support path uses the decoded field and explicit interpolation support. It does not classify samples by color or apply character-specific masks. The former separate surface BVHs, opacity reweighting, LayerNorm batching and local CuMesh geometry corrections remain removed. The CUDA 12.8/Blackwell-compatible toolchain, GPU routing/capacity checks, API authentication, queues, storage, atomic downloads and deployment revision checks remain serving infrastructure.

## 1536 sparse-structure attention qualification

Normal `1536_cascade` requests use SDPA Math exclusively during sparse-structure flow sampling. Dense and sparse attention elsewhere remain FlashAttention; the context restores the original dense backend and PyTorch flags on success or exception. Do not set global `ATTN_BACKEND` or `SPARSE_ATTN_BACKEND` to SDPA. Lower-resolution routes remain unchanged. Preserve `SPATIALA_MEMORY_ONLY=1`, `SPATIALA_RELEASE_UPSAMPLE_CACHE=0`, material recovery and adaptive resolution on the 48 GB endpoint.

The accepted diagnostic at `dae69cc` (job `c0557b195cd24e52a699fb236b005f9f`, knight, seed 42, requested 1536, actual 1408) recovered the skull ROI from 594 raw / 870 final defective pixels to zero at all eight stages, with native downstream RNG, 45.59 GB sampled peak and user-approved GLB quality. This is a validated input, not a proof of universal pinhole elimination. The normal queue release requires a smoke test with the same input and additional representative images/seeds before broad rollout. The diagnostic remains explicitly opt-in and owns its separate backend switch.

## Memory diagnostics and recovery

The [OOM integration notes](OOM-investigation.md) describe the staged investigation, exception cleanup, opt-in probe/replay tools, and the successful RTX 4090 knight replay with the memory fixes. The historical strict 1536 verification below records the subsequent full-resolution export; visual review and repeated-job stability remain pending.

## UV padding validation

`texture-padding.patch` replaces only the pinned exporter's Telea gap filling;
`texture_padding.py` extends nearby covered samples into uncovered texels using
OpenCV distance-transform labels. Directly baked samples, geometry, normals,
UVs, material factors and atlas resolution are preserved. Tests cover black and
transparent donors, shared PBR donors, empty/full coverage, and the patched
exporter's actual CPU material assembly and texture dimensions.

The supplied investigation attributed the repaired knight's dark seam marks to
padding colors blending into nearby skin samples. Its full-resolution repair
improved those marks, but dense UV islands still showed bleeding at coarse mip
levels. This change addresses the padding stage; it cannot restore missing
surface samples or guarantee artifact-free textures for all inputs. The provided
GLB repair/render scripts were not rerun as part of the worker integration.

## Adaptive-resolution validation and historical strict 1536 results

This validation branch restores upstream adaptive resolution from c721c14 while retaining
43be161 material recovery, UV padding and memory optimizations. It removes the forced
token override and reduced-grid rejection. No geometry or texture processing algorithm
is otherwise changed. Production GPU eligibility remains unchanged.

CPU regression checks cover a 1536 request exporting a 1408 mesh with material recovery
still enabled, and a full-1536 export using the same upstream invocation. A controlled
GPU replay and visual checks are pending; this policy is not a proven pinhole repair.

The following results describe earlier strict-resolution revisions, not this branch. The previous c721c14 memory replay decoded at
1408; its 43.70 GiB live and 64.17 GiB sampled device peaks do not measure full 1536.

`material_support.py` uses the same native neighbor weights and feature reduction
as FlexGEMM for directly supported material samples. Zero support triggers a
surface-position interpolation retry, then a local four-voxel search. Residual misses use the nearest occupied center across the decoded field.
A valid black sample with support is retained. The nearest fallback is an
approximation that can cross a material boundary on thin or adjacent surfaces.

The old GLB lacks interpolation weights, so its all-zero covered texels do not
by themselves prove a sparse lookup miss. For historical controlled validation, the original knight was replayed on an isolated 96 GB worker
with seed 42 and the original texture, decimation and remesh settings. Do not use
a verification script that requires exact 1536 or raises the token ceiling. Capture the
`Material support:` counters, sampled and decoded resolutions, device.csv and
resulting GLB. Job f958bbc5fe29 on 6b30248 confirmed 52,916 high-resolution tokens and a 1536 decode. Its export stopped at four residual material misses.

The residual-donor replay `knight-f958-volume-cache-1796384489` subsequently
passed on the dedicated RTX PRO 6000 using a temporary candidate module over
the same 6b30248 image. Five supplied native/CPU regressions passed on the worker.
The generation sampled 52,916 tokens and decoded at 1536 with the same raw
geometry and material-voxel counts as the incident. This bake had 28,443 misses:
11,805 recovered by displayed-surface interpolation and 16,638 by nearest voxel,
including 14 beyond the local radius. Maximum global extrapolation was 4.9905
voxels; `unresolved=0` and `supported_zero_pbr=0`. Different UV packing means
these texel counts need not match the earlier failed export's counts.

The replay produced a textured GLB in 268.006 seconds excluding model loading.
Its SHA-256 is `cccc367c2534e71bd99fb53e91dfc6ba401ee9bcefa7624f85673ee398c7bbd3`.
Visual quality, other inputs and repeated-job stability remain unverified.
For standalone worker-shell replays, explicitly set `HF_HOME=/runpod-volume/hf_cache`,
`TRITON_CACHE_DIR=/runpod-volume/triton_cache` and
`FLEX_GEMM_AUTOTUNE_CACHE_PATH=/runpod-volume/flex_gemm_autotune_cache.json` before
starting Python. Such shells may not inherit the serving startup script's cache
variables; an initial loading attempt was stopped with user approval after it
began downloading a separate container-cache copy.

## Isolated branch images

Dispatch `build-runpod-image.yml` on `fix/adaptive-resolution-material-support`
to publish only `:sha-<full-commit-sha>`. Non-main builds export a separate
`:buildcache-test` cache and never update `:latest`. Main builds retain the production
publication policy. Do not merge this experiment or replace the production worker
until controlled GPU and visual validation succeeds.
