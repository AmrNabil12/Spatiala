# Two-queue deployment and validation

## Routing contract

| Pipeline | Endpoint | GPU class | Endpoint ID |
|---|---|---|---|
| 512, 1024, 1024_cascade | trellis2 | 24 GB | og7nztkaky3z3a |
| 1536_cascade | trellis2_1 | 48 GB | cewspcm27tjvd3 |

Both are Runpod queue-based endpoints. No worker HTTP serving or download is required.
The local client chooses the endpoint from the requested pipeline, not the actual
adaptive decoded grid. In particular a 1536_cascade request decoded at 1408 stays
on trellis2_1. Resume resolves the pipeline from the receipt, verifies the queue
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
only after qualification; on high set 1536_cascade only after qualification.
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
