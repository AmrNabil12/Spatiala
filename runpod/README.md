# Spatiala RunPod worker

The worker wraps Microsoft's TRELLIS.2 pipeline and exporter. The Docker build uses `trellis2/` and `o-voxel/` from this repository and applies `runpod/material-sampling.patch`. Imported revisions are recorded in [third-party notices](../THIRD_PARTY_NOTICES.md).

## Configuration

Use a 96 GB GPU for `1536_cascade` and a separate 24 GB endpoint for `512`, `1024` and `1024_cascade`. GPU capacity is checked on submission and processing. The image supports Blackwell with CUDA 12.8.

Set these values through RunPod's environment/secret configuration:

| Variable | Purpose |
|---|---|
| `HF_TOKEN` | Access to `facebook/dinov3-vitl16-pretrain-lvd1689m` and `briaai/RMBG-2.0`; accept their access terms first |
| `API_KEY` | Worker API bearer authentication; set it for a public endpoint |
| `commit_id` | Optional 7-40-character Git hash prefix expected in the pulled image; checked before services or model loading |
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

Push relevant changes to Spatiala's `main` branch or manually run [the workflow](../.github/workflows/build-runpod-image.yml). It runs CPU tests and publishes `ghcr.io/amrnabil12/spatiala-trellis2:latest` plus `:sha-<full-commit-sha>`. The workflow publishes only; deployment remains a separate RunPod action.

To update future builds through an environment variable, set the endpoint's Container Image once to `ghcr.io/amrnabil12/spatiala-trellis2:latest`. After each successful image publication, set `commit_id` to that build's short hash (at least 7 hexadecimal characters) or full 40-character Git SHA and save/redeploy the endpoint. The workflow summary prints the short value and the complete image revision. RunPod uses rolling releases for endpoint configuration changes; replacement workers pull the configured image. Startup verifies the prefix against the image's full embedded `SPATIALA_REVISION` before any services or model weights load. A stale image or mistyped prefix produces a clear error with the expected/actual revisions. Logs and `/health` retain the full image hash. Prefix matching checks the pulled image; it does not establish uniqueness across Git history, so use all 40 characters for an exact comparison. `COMMIT_ID` and `commit_ID` are accepted aliases; compatible prefixes use the longest check and conflicting values are rejected.

`commit_id` is a version check on the pulled image, not image-tag interpolation or a Git checkout inside the container. It cannot select an older image while `:latest` points at a newer commit. Use the explicit `:sha-<full-commit-sha>` Container Image for rollback or strict artifact selection. See [RunPod rolling releases](https://docs.runpod.io/serverless/endpoints/rolling-releases) for worker replacement and image caching behavior.

### Build speed

The first Spatiala build had no registry cache and took about 43 minutes. The previous repository also needed about 32 minutes for its last cold rebuild, while its cached builds took roughly 1–2½ minutes. A roughly five-minute turnaround is the target for routine cached edits, rather than a limit for every build.

The workflow imports Spatiala's `:buildcache` and the previous `trellis2-runpod:buildcache`, and exports all intermediate layers with `mode=max`. The latter is a fallback for matching layers; incompatible layers still rebuild. Builds sharing this image/cache are serialized and are not interrupted by newer commits while warming the cache.

The Dockerfile keeps native CUDA compilation in a separate stage. TRELLIS Python changes and material-patch edits run in a lightweight source stage and reuse the compiled native packages. The patched o-voxel Python modules overlay the installed package while retaining its compiled extension. Late source copies use Docker's [`COPY --link`](https://docs.docker.com/reference/dockerfile/#copy---link), and the startup script receives its executable permission during COPY, avoiding a final RUN that would require the large base filesystem.

The existing CUDA, PyTorch and extension layers remain compatible with the established Spatiala cache. This Dockerfile change requires a one-time rebuild of the o-voxel installation layer. Subsequent server, TRELLIS Python and material-patch edits can reuse it. Changes to native dependencies, the o-voxel package source, CUDA/PyTorch versions or build architecture flags still require compilation. CI queue time, runner throughput and registry transfers can also affect duration. The generation pipeline, precision and export corrections are unchanged.

RunPod should use `ghcr.io/amrnabil12/spatiala-trellis2:latest` or an immutable published SHA tag. `:buildcache` is a BuildKit cache artifact, not a runnable worker image. The published Spatiala worker image permits anonymous pulls.

Wait for publication before changing the RunPod image reference. A worker started before a build finishes can still pull the previous `latest`. Prefer the exact `:sha-<full-commit-sha>` tag for comparison runs. CI embeds that SHA as `SPATIALA_REVISION`; startup logs and `/health` expose it as `image_revision`. The `server_build` hash identifies only `server.py` and cannot identify changes to the decoder or exporter.

## Decoder normalization

The pretrained 1536 decoders end with 64-channel LayerNorm. A run with 69,716,605 decoded voxels contains 4,461,862,720 feature elements. PyTorch 2.7.1's [vectorized CUDA LayerNorm kernel](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L218) computes `blockIdx.x * N` in 32 bits without a total-element guard. At 64 channels the offset wraps at row 67,108,864, leaving the output tail unwritten and reading/writing earlier rows again. Depending on allocator contents, the tail can appear plausible or contain enormous/nonfinite values. Those values are already wrong before material baking; clipping or texture completion cannot restore the intended decoder result.

`trellis2/modules/norm.py` runs large LayerNorm inputs in row batches below 2^31 elements, preallocating one complete output and copying each normalized batch into its original rows. Both VAE final normalizations and `LayerNorm32` use this helper. The per-row reduction, learned parameters, epsilon, dtype and full voxel count are retained; small inputs use the original single call. Runtime logs report rows, width and batch count when protection is used. The speculative connected-surface material completion is removed. CUDA tests compare batched normalization bit for bit with the original operation at safe sizes; a metadata-only test exercises the full observed shape without allocating its large GPU tensors. A full RunPod rerun is still required to validate the resulting mesh/material field.

## Material export

The upstream exporter retains geometry reconstruction and UV unwrapping. Material projection uses the source mesh **before** hole filling, while the remesher keeps its separate hole-filled geometry BVH. Cleanup can create cap faces without decoded material, so those caps must not become the material reference. The decoder's early `m.fill_holes()` is deferred to the existing export cleanup, after retaining that reference. This also avoids raw-mesh hole connectivity allocation before the example's face limit. `material-sampling.patch` implements this reference separation, delegates sampling to `material_baking.py`, and retains the decoder-memory release before export.

### Native geometry correctness

`cumesh-correctness.patch` applies the fixes described in CuMesh [PR #39](https://github.com/JeffreyXiang/CuMesh/pull/39) and [PR #41](https://github.com/JeffreyXiang/CuMesh/pull/41) to revision `12289e1062f0603f2f0d0771b02e1395d247f26f`. Missing narrow-band corners now return the upstream fix's positive outside-distance value instead of dereferencing `UINT32_MAX`. `Vec3f` constructors are callable on both host and device, so CUB's hole-center reduction starts from a real zero instead of uninitialized host memory. Both changes correct undefined native behavior before material projection; neither invents texture values or changes the requested generation settings.

The `corrected-native-deps` Docker stage installs this pinned, patched CuMesh over the cached dependency stage. The first build compiles CuMesh again, while retaining the existing FlexGEMM, FlashAttention, renderer and o-voxel caches. Subsequent worker/Python edits reuse that correction layer. During build, `check_cumesh_native.py --host-only` compiles the CUDA regressions and executes the poisoned-host-identity check without requiring a GPU. On a CUDA development machine, run the same checker with `--source <patched-CuMesh-checkout>` to also execute 32/64-bit hit/miss lookups and repeated CUB reductions. A real generation remains necessary to measure the effect on the reported unsupported texels; aggregate bake counts alone cannot locate their exact native cause.

The bake samples raw PBR channels, opacity-weighted RGB and an explicit occupancy channel together, in GPU batches. `SparseMaterialGrid` builds one reusable sorted 64-bit voxel index per bake. It matches the [FlexGEMM kernel's](https://github.com/JeffreyXiang/FlexGEMM/blob/6dd94a859c26ee8246888502eada3dd8ad85532e/flex_gemm/kernels/cuda/grid_sample/grid_sample.cu) voxel-center convention and normalized eight-corner interpolation, without rebuilding a full-volume hashmap for each query batch. Source coordinates outside the decoded grid are excluded and reported. Nonfinite source voxels are excluded, and decoded PBR channels are constrained to their physical [0, 1] range before interpolation.

RGB is interpolated as `sum(w * alpha * color) / sum(w * alpha)` and written back as straight RGB for glTF. Alpha, metallic and roughness retain their own interpolation. A fully transparent query retains its original straight RGB. Fully opaque fields match the upstream interpolation within floating-point tolerance, and valid opaque black values remain black. This addresses transparent-neighbor color contamination without brightness thresholds, opaque-surface percentages or nearest-color retouching. Color-space handling follows the upstream exporter.

Unsupported samples are retried on the displayed surface. Gaps are then reconstructed within the original source triangle: query its vertices, edge midpoints and centroid; choose a supported subtriangle enclosing the projected texel; interpolate its full PBR attributes with opacity-aware RGB. The original BVH barycentric coordinates are reused, avoiding unstable coordinate reconstruction on thin triangles. This can texture face interiors introduced by upstream hole filling, where a half-voxel point probe alone finds no material. Exact on-face anchors take priority; only unresolved landmarks receive half-voxel normal probes. No extrapolation outside the source triangle or color/UV-neighbor search is used. A final half-voxel probe handles remaining pointwise quantization gaps. Previously supported samples are preserved.

Remaining visible texels without either direct support or an enclosing supported source-face reconstruction still produce an explicit export error. Inpainting and edge padding remain for UV background/margins. Interpolation extends known face material into missing regions; it cannot reconstruct an unseen design or guarantee the same visual result as a fully populated source field.

The worker logs total/invalid/clamped source voxels, raw per-channel ranges, out-of-bounds coordinates, covered texels, primary misses, surface/triangle/normal recovery, opacity reweighting, zero-alpha samples and unresolved queries. A failed bake also logs up to four unresolved samples' displayed/projected positions, source triangles (in voxel units), and barycentric coordinates, so a subsequent investigation has geometric evidence rather than only a count. `clamped_voxels` counts any source voxel with an out-of-range channel, including small decoder overshoots; it is separate from missing material support. The method cannot correct an intentionally or incorrectly generated opaque black marking in the source field. The exporter still uses Microsoft's `OPAQUE` material mode; adding transparent-material export is a separate task. Validate appearance and timing on actual RunPod outputs; synthetic tests establish the interpolation/validity behavior, not universal image quality.
