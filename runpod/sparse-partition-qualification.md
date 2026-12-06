# Bounded decoder sparse convolution — GPU qualification

## Evidence
The 48 GB RTX 6000 Ada test (job 6f266f52aa844ae69a6cb7e230d45efd, image 6ee9663) reached adaptive 1408 and failed in shape decoder stage 3 block 4 C2S conv2. FlexGEMM neighbor map post-processing requested 4.42 GiB with 39.76 GiB PyTorch allocated. Device observed peak 43,439,620,096 bytes; cap 45,000,000,000 bytes. Do not raise the cap.

## Implementation
- Decoder-only inference context, unchanged stock backend for smaller tensors and training.
- CPU recursive spatial partitioning with complete per-layer halos, batch isolation, original coordinate order, and capped halo-inclusive native call size. No full-size FlexGEMM neighbor map on partitioned layers. Local maps are never stored in global cache.
- C2S expands both branches with the same parent/child mapping, normalizes and activates each bounded chunk directly into the main output, retains compact skip and adds into the fresh convolution output in chunks. Existing cached subdivision path stays unchanged.
- No changes to adaptive resolution, latent token cap, material recovery, UV padding, mesh conversion or queue protocol.
- Detach inference-only convolution weights, bias and features before the native call so FlexGEMM's ctx.needs_input_grad cannot request backward-only maps. No parameter copies or global requires_grad changes.
- No new native kernel or wheel required. CPU partitioning and repeated local map builds may increase wall time; exact GPU numerical equivalence is not yet demonstrated.

## Deployment defaults
SPATIALA_SPARSE_TILE_ROWS=1048576 (includes halo)
SPATIALA_SPARSE_PARTITION_THRESHOLD defaults to 12000000 on 48 tier and 4000000 on 24 tier.
Existing decoder/geometry row chunks remain 131072. Invalid positive integers fail explicitly.
No config change required to use defaults. For the first qualification job set SPATIALA_VALIDATE_SPARSE_PARTITION=1. The worker runs a small real-CUDA comparison of stock, detached and tiled FlexGEMM before loading weights, once per worker. Failure aborts generation, rather than silently proceeding. Remove the flag after qualification.

## Qualification gates
1. CI CPU tests and image publication must pass. Enable the native FP16 parity check with SPATIALA_VALIDATE_SPARSE_PARTITION=1; it compares stock, detached and tiled convolution at two tile sizes, dilation variants and batches. Additional native dtype and production-shape comparisons are required before broad qualification. CPU dictionary test establishes indexing/neighborhood semantics, not CUDA numerical equality.
2. Repeat knight at seed42, requested 1536_cascade, texture2048, 2M decimation; verify actual 1408 and shape/texture/geometry/export complete. Record per-stage device memory and tile logs. No increased cap, reduced token limit, extra fallback, or missing output.
3. Compare geometry, subdivision, face counts, pinholes, texture support and UV padding against accepted baseline; floating-point variation may change topology.
4. Repeat on cold and warm workers, more inputs including natural 1536, and qualify standard 24 tier separately. Do not label production-qualified from CPU tests or one successful job. If another OOM occurs, use its profile; no blind retries.
