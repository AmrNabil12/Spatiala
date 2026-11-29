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

### Build speed

The first Spatiala build had no registry cache and took about 43 minutes. The previous repository also needed about 32 minutes for its last cold rebuild, while its cached builds took roughly 1–2½ minutes. A roughly five-minute turnaround is the target for routine cached edits, rather than a limit for every build.

The workflow imports Spatiala's `:buildcache` and the previous `trellis2-runpod:buildcache`, and exports all intermediate layers with `mode=max`. The latter is a fallback for matching layers; incompatible layers still rebuild. Builds sharing this image/cache are serialized and are not interrupted by newer commits while warming the cache.

The Dockerfile keeps native CUDA compilation in a separate stage. TRELLIS Python changes and material-patch edits run in a lightweight source stage and reuse the compiled native packages. The patched o-voxel Python modules overlay the installed package while retaining its compiled extension. Late source copies use Docker's [`COPY --link`](https://docs.docker.com/reference/dockerfile/#copy---link), and the startup script receives its executable permission during COPY, avoiding a final RUN that would require the large base filesystem.

The existing CUDA, PyTorch and extension layers remain compatible with the established Spatiala cache. This Dockerfile change requires a one-time rebuild of the o-voxel installation layer. Subsequent server, TRELLIS Python and material-patch edits can reuse it. Changes to native dependencies, the o-voxel package source, CUDA/PyTorch versions or build architecture flags still require compilation. CI queue time, runner throughput and registry transfers can also affect duration. The generation pipeline, precision and export corrections are unchanged.

RunPod should use `ghcr.io/amrnabil12/spatiala-trellis2:latest` or an immutable published SHA tag. `:buildcache` is a BuildKit cache artifact, not a runnable worker image. The published Spatiala worker image permits anonymous pulls.

## Material export

The upstream exporter retains geometry reconstruction, UV unwrapping and projection. `material-sampling.patch` delegates attribute sampling to `material_baking.py` and retains the decoder-memory release before CuMesh connectivity allocation.

The bake samples raw PBR channels, opacity-weighted RGB and an explicit occupancy channel together, in GPU batches. `SparseMaterialGrid` builds one reusable sorted 64-bit voxel index per bake. It matches the [FlexGEMM kernel's](https://github.com/JeffreyXiang/FlexGEMM/blob/6dd94a859c26ee8246888502eada3dd8ad85532e/flex_gemm/kernels/cuda/grid_sample/grid_sample.cu) voxel-center convention and normalized eight-corner interpolation, without rebuilding a full-volume hashmap for each query batch. Source coordinates outside the decoded grid are excluded and reported. Nonfinite source voxels are excluded, and decoded PBR channels are constrained to their physical [0, 1] range before interpolation.

RGB is interpolated as `sum(w * alpha * color) / sum(w * alpha)` and written back as straight RGB for glTF. Alpha, metallic and roughness retain their own interpolation. A fully transparent query retains its original straight RGB. Fully opaque fields match the upstream interpolation within floating-point tolerance, and valid opaque black values remain black. This addresses transparent-neighbor color contamination without brightness thresholds, opaque-surface percentages or nearest-color retouching. Color-space handling follows the upstream exporter.

Unsupported samples are retried on the displayed surface. Gaps are then reconstructed within the original source triangle: query its vertices, edge midpoints and centroid; choose a supported subtriangle enclosing the projected texel; interpolate its full PBR attributes with opacity-aware RGB. The original BVH barycentric coordinates are reused, avoiding unstable coordinate reconstruction on thin triangles. This can texture face interiors introduced by upstream hole filling, where a half-voxel point probe alone finds no material. Exact on-face anchors take priority; only unresolved landmarks receive half-voxel normal probes. No extrapolation outside the source triangle or color/UV-neighbor search is used. A final half-voxel probe handles remaining pointwise quantization gaps. Previously supported samples are preserved.

If a gap spans multiple source triangles, a final step completes the material field along the exported mesh's connected edges. It samples mesh vertices using the same cached voxel index and original BVH projection, then uses already supported visible texels to seed vertices whose voxel samples are missing. Remaining unknown vertices solve a positive inverse-edge-length graph Laplacian with supported values fixed. Raw PBR channels and premultiplied RGB are solved together; only still-unsupported texels receive the resulting barycentric interpolation. This extends boundary material across a connected gap instead of repeatedly increasing a point-probe radius.

The graph uses geometric vertex IDs before UV splitting (`out_vmaps`), so UV seams retain connectivity and unrelated islands or disconnected nearby surfaces cannot exchange material. The sparse CPU system contains only unknown vertices and is constructed only when local recovery leaves unsupported texels; generation settings and native build dependencies are unchanged. Components without any sampled vertex or visible-texel evidence remain unsupported and still produce an explicit export error. Inpainting and edge padding remain for UV background/margins. Material completion interpolates known boundary data; it cannot reconstruct an unseen design or guarantee the same visual result as a fully populated source field.

The worker logs total/invalid/clamped source voxels, raw per-channel ranges, out-of-bounds coordinates, covered texels, primary misses, surface/triangle/normal recovery, `surface_graph_recovered`, vertex misses/seeds/unanchored vertices, opacity reweighting, zero-alpha samples and unresolved queries. `clamped_voxels` counts any source voxel with an out-of-range channel, including small decoder overshoots; it is separate from missing material support. The method cannot correct an intentionally or incorrectly generated opaque black marking in the source field. The exporter still uses Microsoft's `OPAQUE` material mode; adding transparent-material export is a separate task. Validate appearance and timing on actual RunPod outputs; synthetic tests establish the interpolation/validity behavior, not universal image quality.
