# Cavity localization · GPU Test 1

Only the first generation is in scope. The three remote actions below are separate from local calibration. No baseline comparison is valid until the new attempt reproduces the shallow target and the controls agree.

## Verified reference

The matching job is `4da80164bbd94cfe8d13645d0f4b6d72`, attempt `24ce0864ab354869ba05fc84269d14b2`, revision `1c4f38165e60ef479429e18bc04cd070194a1781`. Local evidence lives in `output/20261213_001428/00_motherboard`. Its downloaded manifest matches the local GLB and receipt. A later 4096 texture job is excluded.

| Evidence | SHA-256 |
|---|---|
| motherboard_new.glb | `0ca930b993ba5f3791c9ce85a2792b5543ea6ad3e3763a0b1ce9eb181d4b43e8` |
| staged input.png (JPEG bytes) | `9a7137fb510605612de53f7d2c38854b39e5022c21c91c319efda4b3fc0dff85` |
| canonical request fingerprint | `4396dbca807b843c97625d0ae337b714c777b7c919b30ea7dca6118f15d88dfb` |
| canonical camera configuration | `716d351e43c4476c60af219e93c9729d8dfec76a63ae764fe09fbb2e165869b8` |

The receipt names input.jpg. The local example WebP differs from the hash in the investigation plan. Replay stages the verified object directly without conversion, enhancement or Unity. Settings are 1536_cascade, decoded 1536, seed 42, preprocess enabled, decimation 2,000,000, texture 2048, remesh enabled, band 1, project 0, WebP extension off. The original GLB has 1,683,409 vertices and 1,895,595 faces. Historical duration was 484.64 seconds. The measured device peak was 23,114,022,912 bytes during texture baking, with 8,908 samples at 50 ms. The original job has no profile prefix or detailed log on this volume. GPU SKU, package/driver builds, image digest, checkpoint revisions, backend and allocator environment cannot be proven from these historical records. Preserve the existing cached weights. The diagnostic build pins the inspected CuMesh revision. New provenance includes installed package versions, cached model refs, environment, GPU and driver information. Cached refs alone cannot establish historical model identity.

## Reproduce locally

From PowerShell in the existing checkout, use the project environment and a C++17 g++ on PATH. The calibration command verifies all three identities and writes a new directory under `output/cavity-test1`. The pointer `calibration.json` identifies the current report.

```powershell
Set-Location D:\GraduationProject
$py = '.\venv\Scripts\python.exe'
$env:CUDA_VISIBLE_DEVICES = '-1'
& $py -m unittest discover -s tests -q
if ($LASTEXITCODE) { throw 'Local tests failed' }
& $py -m tools.cavity_test1 calibrate
if ($LASTEXITCODE) { throw 'Calibration failed' }
```

## Publish the diagnostic image after approval

The branch has its own push trigger. Push only this branch. The build uses the diagnostic native reader and publishes a full-SHA tag. Production latest is untouched.

```powershell
Set-Location D:\GraduationProject
if ((git branch --show-current) -ne 'diagnose/cavity-preservation') { throw 'Wrong branch' }
$sha = git rev-parse HEAD
git push -u origin HEAD:refs/heads/diagnose/cavity-preservation
if ($LASTEXITCODE) { throw 'Push failed' }
"ghcr.io/amrnabil12/spatiala-trellis2:sha-$sha"
"https://github.com/AmrNabil12/Spatiala/actions/workflows/build-runpod-image.yml?query=branch%3Adiagnose%2Fcavity-preservation"
```

Wait for both CI jobs to succeed on that exact SHA. Verify the full tag in the build summary. The deploy command uses the full SHA for both the image and commit_id.

## Deploy once, then submit once

Use a privately configured RUNPOD_API_KEY with endpoint read/create and queue access, the runpod S3 profile, and a populated model cache on volume 2eqou34alb. If gated models require authentication, set SPATIALA_HF_SECRET_REF to a RunPod secret reference for HF_TOKEN before deployment. The helper reads the original queue settings through the [RunPod API](https://docs.runpod.io/api-reference-v2/serverless/get-a-serverless-endpoint) and [creates a separate queue](https://docs.runpod.io/api-reference-v2/serverless/create-a-serverless-endpoint). It reuses the GPU pools, disk, registry ID, memory optimizations, allocator settings and provisioned volume quota. It sets US-IL-1, min 0, max 1, timeout 1,800,000 ms and qualifies only 1536_cascade. The worker checks for a single RTX 6000 Ada before loading weights. A pool may assign another device, which will fail this check. Check the new endpoint and image before submission.

```powershell
Set-Location D:\GraduationProject
.\venv\Scripts\python.exe -m tools.cavity_test1 deploy
```

After the isolated endpoint is ready, the following command stages the exact bytes, submits one generation, waits, verifies and downloads its evidence.

```powershell
.\venv\Scripts\python.exe -m tools.cavity_test1 submit
```

If the wait or download times out, use only the following command.

```powershell
.\venv\Scripts\python.exe -m tools.cavity_test1 resume
```

Keep deployment.json and job-receipt.json under output/cavity-test1. Exclusive creation prevents duplicate requests. If deployment creation times out, reconcile the recorded name against RunPod before taking further action. For an uncertain submission, check the durable manifest and claim by client_job_id. Resume never re-submits. The attempt directory includes the verified GLB, device-memory report, event log, stage CSV and indexed evidence. The ZIP excludes the GLB and caches. Retire only the isolated endpoint after evidence verification. The original endpoint requires no rollback.

## Camera and metric contract

`runpod/motherboard.json` is an example of the strict v1 schema. Another object can supply its own inline `cavity` block via `RunpodQueueClient.submit(..., cavity=Config.model_validate(data))` with the same worker opt-in. No path or script is accepted in the payload. Ordinary requests keep the original schema and execution. For offline use on another object with a trusted local library, run the following after calibration, replacing the three local file arguments.

```powershell
.\venv\Scripts\python.exe -m runpod.cavity_depth object.glb views.json output\object-calibration --library output\cavity-test1\libgeometry_depth.so
```

Views specify GLB position, focal point, up, full square size, half extent, exclusive crop, near/far clips, erosion in pixels and polygon regions. Planes are [intercept, slope_x, slope_y] in forward camera depth at crop pixel centers. Matrices map homogeneous GLB or upstream positions to crop coordinates and forward depth. Upstream maps to (x,z,-y) in GLB space. Reload uses world transforms for all scene nodes. The rear view looks from negative X toward positive X with Y up and positive Z right. The connector is at the left of the I/O strip as in the receipt image. The second view rotates about Y. The top view looks down on a ring with the PCB behind it.

The two interior masks estimate opening locations from the image and housing. Three pixels of erosion avoid uncertain boundaries. The rear reference plane is 0.583 from the camera. The oblique plane represents the same wall. The central threshold 0.004 is roughly half the smaller mask height in world units and six cells at 1536. Sensitivity thresholds 0.002 and 0.006 span about three to nine cells. These are normalized diagnostic distances. No physical connector dimensions are assumed.

| Reference region | Median depth relative to plane | Shallow at 0.002 | No hit |
|---|---:|---:|---:|
| Rear upper | +0.000227 | 100% | 0% |
| Rear lower | −0.000199 | 100% | 0% |
| Oblique upper | +0.000242 | 100% | 0% |
| Oblique lower | −0.000210 | 100% | 0% |
| Top ring interior | +0.058289 | 0% | 0% |

The GLB first surface is shallow at both expected openings across all thresholds. The ring shows why a deeper hit can indicate an opening. A no-hit pixel has no intersection within the clip interval. Magenta denotes these pixels. The two nearest distinct hits, local triangles and position-welded edge summaries help resolve ambiguity. Windowed loops cannot establish global watertightness. Texture previews sample base color without lighting or backface culling.

Inspect stages.csv in capture order. Times are synchronized elapsed wall times and include nested observations. Local triangle deltas compare unique position triples across captures, independent of seams and winding. Check skips, effective grid, material logs, memory and registration first. A median shift above 0.002 or missing-hit fraction change above 5 percentage points on controls flags registration for inspection. Do not align to the defect. Investigate a change in recessed area exceeding 10 percentage points across adjacent thresholds with consistent views and stable controls. This is a screening tolerance, not a measured repeatability bound. Confirm with local geometry before attribution. Sparse counts are cell-center support, never proof of surface shape. A single run cannot establish causality.

The worker reserves 2 GiB free plus 256 MiB each for profile and GLB. Its 48 decimal GB budget retains the existing 1 GiB allocator margin. Each camera keeps at most 120,000 local triangles, converter fields cover up to 100,000 cells, and native snapshots are capped at 96 MiB with direct CPU transfers of at most 262,144 rows. Export fill reuses the production read. Final simplification and nested degenerate cleanup use the diagnostic CuMesh binding, avoiding device copies. Missing snapshots or limits mark the trace incomplete. Never interpret a skipped observation as unchanged geometry.
