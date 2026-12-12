# Two-queue deployment and validation

## Routing contract

| Request | Endpoint | GPU class | Endpoint ID |
|---|---|---|---|
| 512, 1024, 1024_cascade with texture below 4096 | trellis2 | 24 GB | og7nztkaky3z3a |
| 1536_cascade at any texture size, or any pipeline with texture 4096 | trellis2_1 | 48 GB | cewspcm27tjvd3 |

Both are Runpod queue-based endpoints. No worker HTTP serving or download is required.
The local client chooses the endpoint from the requested pipeline and texture size,
not the actual adaptive decoded grid. A 4096 atlas uses trellis2_1 without changing
the requested generation pipeline. Its route-specific key and timeout apply too. In particular a 1536_cascade request decoded at 1408 stays
on trellis2_1. Resume resolves the pipeline and texture size from the receipt, verifies the queue
ID against that receipt and uses S3 directly if a valid completion already exists.

## Local environment

```dotenv
SPATIALA_RUNPOD_ENDPOINT_ID=og7nztkaky3z3a
SPATIALA_RUNPOD_1536_ENDPOINT_ID=cewspcm27tjvd3
RUNPOD_API_KEY=
SPATIALA_TRANSPORT=runpod_queue_s3
SPATIALA_S3_PROFILE=runpod
SPATIALA_S3_BUCKET=gc15c7eo5n
SPATIALA_S3_REGION=eu-ro-1
SPATIALA_S3_ENDPOINT=https://s3api-eu-ro-1.runpod.io
```

Set the shared API key privately, or use SPATIALA_RUNPOD_API_KEY and
SPATIALA_RUNPOD_1536_API_KEY for distinct endpoint-scoped credentials.
Remove old TRELLIS2_*_POD_URL and legacy API key variables. Restart the shell.
Do not place keys in source control or manifests.

## Worker configuration

Deploy the same verified immutable SHA image on both endpoints. Set commit_id to
that SHA. Both require the existing mounted /runpod-volume, actual quota bytes,
HF token if needed, active workers 0, maximum workers 1, queue mode and a short
idle timeout. Set SPATIALA_GPU_TIER=24 on trellis2 and 48 on trellis2_1.
Set SPATIALA_QUALIFIED_PIPELINES=512,1024,1024_cascade on the standard endpoint
only after qualification. On the high endpoint admit `1536_cascade` and the lower
pipelines used for 4096 atlases (for example
`SPATIALA_QUALIFIED_PIPELINES=512,1024,1024_cascade,1536_cascade` after qualification).
The GPU guard still rejects lower pipelines with smaller atlases on that endpoint.
For an isolated test endpoint temporarily admit exactly the route under test.
Set SPATIALA_MEM_PROFILE=1 for qualification. Keep the 48,000,000,000-byte observed device
budget for high and a 23 GB standard budget (or less if physical capacity requires).
GPU capacity is checked before loading and per request; 96 GB is not accepted.
Neither budget is guaranteed for every input; monitor and qualify actual hardware.

## Validation

1. CPU CI must pass and the immutable test image must publish.
2. Run each CLI pipeline and verify the corresponding queue receives exactly one job.
3. Submit an intentionally wrong route to each worker and verify rejection before model load.
4. Verify S3-only resume after worker idle shutdown; check receipt endpoint identity.
5. On each GPU class compare GLB quality, actual resolution, memory profile and sampled device peak.
6. Do not merge or deploy production until the GPU tests pass.

For the restarted memory-only 48 GB experiment, see [baseline-memory-only.md](baseline-memory-only.md). Enable SPATIALA_MEMORY_ONLY=1 on the high-resolution test worker only. Leave it unset or 0 to use the restored baseline processing. Do not retain the old geometry, partition or chunk settings.

## Unity handoff

Normal `generate.py` runs atomically copy the verified local `mesh.glb` into
`unity_export/<image-stem>_<requested-pipeline>_<texture-size>.glb`, then launch
Unity or request a hot-load if the editor is already open. For example:
`knight_1024_cascade_4096.glb`. Resume uses the original receipt parameters and
image name, not current CLI defaults or the enhanced input's temporary filename.
`--no-unity` remains the explicit generate/download-only option.

This routing change does not enable the 1536 SDPA Math override or material-support
path for a different requested pipeline. The validated 1536 processing, scoped
attention restoration, material recovery, UV padding and memory fixes are preserved.
