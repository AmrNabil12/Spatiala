# One-shot decoder diagnosis (opt-in)

The CPU replay of job c976313e22644651b1bdf2e3e5d0fc17 proved exact local
converter parity: 321,691 vertices, 265,643 core triangles, all 6,908 depth
pixels. Raw depth already shows the recess, and simplification amplifies it.
The next question is sparse-field ancestry and numerical parity, not export.

The separate queue action uses the staged image of an existing completed job
and checks its input SHA256 and generation parameter fingerprint. Capture keeps
the original pipeline.run sampling path including texture-latent sampling to
preserve shared cache context. It replaces only the terminal decode_latent
boundary in that explicitly diagnostic request, invokes original shape decode
with the established memory-only context, and stops without texture decoding,
hole filling, simplification, UV or GLB export. Production requests and native
dependencies are unchanged. Never invoke normal generate.py for this action:
its contract requires a GLB; diagnostic completion is a separate manifest.

## Deployment and capture
Keep the same 48 GB RTX 6000 Ada, same image volume, parameters and existing
memory-only flags. Set SPATIALA_DECODER_DIAGNOSTICS=1, SPATIALA_MEM_PROFILE=1,
SPATIALA_GEOMETRY_TRACE=1, SPATIALA_GEOMETRY_DEPTH=1, SPATIALA_DUAL_GRID_ROI=1,
SPATIALA_MEMORY_ONLY=1, SPATIALA_RELEASE_UPSAMPLE_CACHE=0.
Use 3600 second execution timeout. Quota headroom must be at least 2 GiB.
The evidence cap is 1 GiB compressed; each raw array <=1 GiB. Additional
previous ROI/depth evidence is bounded separately. CPU copies are synchronous
and add runtime. No GPU gathering, production chunking or activation retention.

See tools/submit_decoder_diagnostic.ps1 for the explicit request. Capture from
the known completed c976313e22644651b1bdf2e3e5d0fc17 job, with its exact
input SHA256 and parameter values. The client prints a new job ID and request
ID; never resubmit a timed-out request blindly. Download that job prefix
after queue terminal state, including diagnostic-manifest.json,
device-memory.json, profile-*/decoder-evidence, geometry-depth raw map,
dual-grid-roi and events.jsonl. On failure retain the partial artifacts.
The normal queue manifest/GLB protocol is intentionally unchanged.

## Evidence and CPU analysis
- Typed, hashed processed image, conditioning, sparse structure, low latent,
  upsample coordinates, quantized coordinates, high shape latent, texture latent.
- All four subdivision parent coordinate arrays and eight logits at both
  cascade and final shape decoding. Actual child count and ordered hash,
  complete final child coordinates, pre-activation seven-channel ROI.
- Native convolution samples for every observed shape decoder convolution
  inside decoder blocks, both passes. Up to 12 output rows (six spatial
  targets, six distributed controls) and eight output channels per call,
  all actual input channels, weights, bias, native neighborhood indices
  and their actual feature/coordinate rows. CPU slices only; no replacement.
- Sampled LayerNorm modules, CPU residual round-trip hashes, exact geometry
  model weights/provenance, existing runtime/native-source hashes and
  autotune-cache hash before/after.
- Raw geometry depth and converter input/output ROI, prior raw/latent
  fingerprint comparison if the source profile remains on the volume.

python -m runpod.decoder_evidence PATH/decoder-evidence --output comparison.json

The CPU analyzer validates the evidence hashes and streams expected child
coordinates using the original >0 rule and child bit ordering. It checks
sampled native neighbor maps against complete matching coordinate checkpoints,
computes float64 reference convolution and LayerNorm, and reports residual
round-trip equality. Different accumulation and output rounding may cause
small numerical differences: no arbitrary pass threshold or production gate.
Sampled arithmetic is screening, not proof of full-scale upstream parity.
LayerNorm inline functional calls, upstream diffusion internals and arbitrary
GPU races are not comprehensively sampled. The local CPU can additionally
trace ancestry of any voxel coordinate from the saved complete fields.

## Reuse the checkpoint
Only if CPU findings warrant a targeted replay: submit diagnostic=replay-shape
with source_job_id equal to the completed capture job ID. Same input SHA256
and params required; loading the verified NPZ bypasses all diffusion and
image conditioning. The new job captures the final shape evidence again,
compares raw hashes to the original capture. A fresh SparseTensor may have
different cache/RNG context; a mismatch is reported, not automatically
attributed to decoder changes. No full-size original/unoptimized decoder
run is attempted on 48 GB, and no new native binary is compiled. If sampled
evidence suggests an operator discrepancy, isolate its original vs optimized
implementation on a matched small fixture locally before paying for another
full-size replay. Final production validation is separate, only after a
specific fix is supported by evidence.
