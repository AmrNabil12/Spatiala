# 48 GB queue qualification

The runtime applies inference-only row chunking for ConvNeXt MLP/residual and the
decoder output head, chunked/fused residual normalization and SiLU, selective FlexGEMM neighbor
cache eviction at the old scale's final convolution, CPU mesh offload during texture decode, and two-pass weighted
geometry conversion. The vendored upstream sources remain pinned. Training and
unweighted mesh conversion keep the stock path. No token budget, subdivision
threshold, split rule, sampler, material recovery or UV padding changes.

Default chunk sizes: 131072 rows for both decoder and geometry. Override with
SPATIALA_DECODER_CHUNK_ROWS and SPATIALA_GEOMETRY_CHUNK_ROWS if measured need.
The queue samples total device memory every 50 ms and at outer stage boundaries;
device-memory.json is stored in the attempt even on failure. The allocator cap
is 45,000,000,000 bytes minus 1 GiB for native allocations. Neither a sampled
peak nor the allocator cap proves an absolute device-wide ceiling; transient
native allocations may escape sampling. An observed overrun prevents manifest
publication. Detailed SPATIALA_MEM_PROFILE=1 traces include decoder blocks; the device-memory report
also attributes samples to those blocks and the manifest summarizes the sampled peak.

## Validation sequence

1. Build the SHA-tagged branch image, only after CPU CI passes.
2. Create a test queue with one 48 GB-class GPU for 1536_cascade, and a separate 24 GB-class queue for the other pipelines,
   active workers 0, max workers 1, shortest supported idle timeout and the
   persistent network volume mounted at /runpod-volume. Set the actual quota
   bytes, HF token, commit_id, SPATIALA_MEM_PROFILE=1 and explicitly admit the
   pipeline being tested with SPATIALA_QUALIFIED_PIPELINES. Do not treat this
   temporary test configuration as production qualification.
3. Run 512 then 1024/1024_cascade on the 24 GB queue, then 1536_cascade on the 48 GB queue with knight seed 42, 2M faces,
   4096 texture, original preprocessing and remeshing. Collect device-memory.json,
   events.jsonl, GLB and completion manifest. Compare decoded resolution, mesh
   topology and material/Unity views with adaptive baseline. Repeat on other
   dense images and cold/warm runs. A successful CPU test does not qualify CUDA.
4. If OOM or observed use exceeds the route budget (23 GB standard, 45 GB high, subject to physical capacity): retain diagnostics, identify the block or
   native operator, reduce chunk size only if its workspace dominates, and repeat.
   Do not silently downgrade resolution or disable material fixes. Do not admit
   an unqualified pipeline into production.
5. Check scale-to-zero independently of downloading by suspending the local
   client after submission and resuming its receipt after worker shutdown.
