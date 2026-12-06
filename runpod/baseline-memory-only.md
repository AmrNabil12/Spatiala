# Spatiala — baseline restoration and memory-only restart

## Recovery point

- Original accepted processing: d6e02cd4bf712aea9d2aa1f7cd46508cfe765b2f, workflow 47562690074 (successful).
- Queue-only rollback: a972a638f9a47616e4844fa894c07aea3554ec89, workflow 47662238276.
- All 535 tracked files under trellis2/ and o-voxel/ verified identical to the accepted baseline; original runtime converter lifetime, LayerNorm lifetime, CuMesh cache release, material recovery and UV padding patches restored. The server calls the original pipeline.run, mesh.simplify(16777216), and original to_glb.
- Queue transport, durable job claims, independent S3 transfer, per-route endpoint selection, actual decoded resolution metadata and existing memory profiling remain. Main is not changed. The previous experimental history remains accessible without a force push.
- Remove partitioning, streamed decoder/geometry chunks, custom remesher, alternate band/projection search, cost-constrained simplifier, surface gates and geometry quarantine. Do not introduce any equivalent replacement.

## Evidence and budget

The previous accepted 96 GB profile c6d043a0c162 used effective resolution 1408 with 49,124,895 material voxels, and completed generation in 440.26 s (profiled). Shape decoder peak live PyTorch allocation was 47,697,517,056 bytes; texture 45,245,623,296 bytes. Maximum reserved 64,051,216,384 bytes; observed total device use at texture decoder exit was 64,792,821,760 bytes. The latest failed experimental job a2446a6a5aad4ff682d19a3c276c46e4 used only 25.14 GB sampled device peak, but terminated at 7,987,924 faces, so its memory success is not a valid quality baseline.

Target: at most 48,000,000,000 bytes device-wide observed, not 48 GiB. Keep a 1 GiB PyTorch allocator margin (46,926,258,176 bytes on the usual RTX 6000 Ada, unless device capacity imposes a lower limit). A 50 ms sampling monitor and allocator cap are useful evidence, not proof of short-lived native allocation limits. Do not change resolution, precision, seed, token allowance, native algorithm, convolution order, geometry, material or requested export parameters.

## Implemented memory-only changes

Opt-in SPATIALA_MEMORY_ONLY=1 for the high test queue. With it disabled the inference path is the queue-only baseline (the 48 GB observed budget policy applies in either mode). Standard queue should keep it disabled.

1. The accepted baseline already freezes the texture decoder, because FlexGEMM reads ctx.needs_input_grad inside its custom autograd forward even under torch.no_grad. Extend the same policy to the shape decoder by calling requires_grad_(False) after loading weights. No parameter data is modified; no numerical operator is replaced. Native full-tensor masked implicit GEMM, hash map, gray-code computation, argsort, output kernel and cache reuse remain in place. The native no-backward cache omits three N*27 int32 workspaces (transposed map, transposed mask, prefix sum) and the two valid-signal arrays; at 49.12M rows the three theoretical buffers alone total approximately 15.92 GB. This is potential workspace avoided, not measured peak savings. Review native parity canary for both 32/64 channels and two dilation configurations. It compares all three full forward-cache arrays and FP16 output bytes (no tolerance), then repeats with the reused cache. It fails before weight loading if inconsistent. No partition, no approximation. Small fixture parity is not end-to-end equivalence.
2. In low-VRAM decoding at effective resolutions >=1280, copy the complete decoded shape mesh (vertices, faces, optional vertex attrs) to CPU after shape decoding and before texture decoding. The texture decoder uses texture latents and subdivision guides, not the mesh. Release unused CUDA allocator reservations once, then execute the unchanged texture decoder. Drop the consumed guide-list reference and restore all original mesh tensors to their original device before the baseline hole-fill loop. No CPU geometry calculations, no data casts or subdivisions, no row batching. Expected temporary saved resident geometry is roughly 2 GB for a 49M-vertex mesh with about 140M triangles; actual memory and transfer time depend on the input. Full-precision copies preserve data. Existing CuMesh cache release remains. Use blocking copies for correctness; do not introduce streams or pinned memory until measured necessary.
3. Keep the existing device-wide sampler and PyTorch allocation cap. The high policy changes from 45 GB to the requested maximum of 48 decimal GB; standard stays 23 GB. Never retry by silently lowering resolution or texture settings. An over-budget observed completion is rejected. This is a memory-only guard, not a geometry quality gate.

## Qualification

- CPU CI: original vendor fingerprints, queue/S3 round trip and resume, original adaptive mesh/texture calls, frozen weight equality, source patch reversibility, whole mesh byte/ordering checks, memory guard rejection. CUDA tests skipped on CPU; require startup native parity on the actual image.
- Use only a newly initialized RTX 6000 Ada 48 GB worker with the immutable SHA image, same network volume and queue settings. Test the exact knight image, seed 42, requested 1536_cascade, 2M faces, texture 2048, same original remesh band 1 and project 0. Do not enable enhancement. Record input hash, actual decoded resolution, native canary results, observed peak/stage, live/reserved allocation peaks, runtime and GLB.
- Confirm completion manifest, S3 artifact checksum and GLB readability. Compare actual GLB against the accepted baseline visually (skull, fine details, pinholes, texture). GPU architecture differences can prevent bit-identical end-to-end outputs; compare same-device runs if possible. No claim of equivalent quality based only on native canary or counts.
- Profile shape decoder and texture decoder stages; if memory still exceeds budget, do not reintroduce batches. Inspect allocator snapshots and last-use lifetimes first. Consider one further small device-residency or reference-release change only with evidence of a concrete live buffer. No automatic alternative algorithms. If mandatory single full-tensor operation alone exceeds capacity, report that constraint instead of claiming a fix.

## Deployment

Worker: HF_TOKEN (private), commit_id matching image, SPATIALA_MEM_PROFILE=1, SPATIALA_VOLUME_QUOTA_BYTES=20000000000, SPATIALA_GPU_TIER=48, SPATIALA_QUALIFIED_PIPELINES=1536_cascade, SPATIALA_WORKER_MODE=queue, SPATIALA_MEMORY_ONLY=1. All previous experimental geometry, chunk, partition and surface flags can be removed. Standard uses tier 24 and its three routes, SPATIALA_MEMORY_ONLY=0. Existing queue endpoint and AWS config stay unchanged. Current client supports a configurable execution policy; use 3600 s on the endpoint and SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS=3600 locally for the diagnostic run, client --timeout 4200. No automatic job submission by this change.

CI and real hardware qualification are distinct. Do not merge main or claim the 48 GB goal is achieved until the hardware run succeeds with acceptable GLB quality.
