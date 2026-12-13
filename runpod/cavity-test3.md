# GPU Test 3 — bounded causal investigation

Source: completed Test 2 job e8a41de94ee743e88eb2cc65fb4b7b1f, attempt a710d1f3a5464831affd4e004deddbc6, exact indexed evidence 31719d7b72fdcbf1c8a9b8902493a3d76876556bc7ce80803d4191a6776ec346. The source must remain on network volume 2eqou34alb and in output/cavity-test2 on the local PC.

## Scope

3A is entirely local: use matched native converter triangles and the four frozen camera views. Suppress only triangles whose three vertices lie within a chosen eroded expected-interior region and a narrow depth band around its reference plane. Re-render all views at each of the three preexisting thresholds. Preserve rim/housing/control polygons. This is diagnostic excision, not a production mesh repair: no-hit rays may be artificially created holes.

3B is one explicit RunPod diagnostic job. No pipeline.run, sparse diffusion, low-resolution shape diffusion, cascade upsampling, texture sampling or decoding, hole filling, remeshing, simplification, UV or GLB generation. Reuse complete Test 2 coordinates and conditioning. Reconstruct preceding CPU RNG draws rather than executing the corresponding models. Compare actual noise and original high latent exactly; abort the alternative if the historical baseline cannot be reproduced. Recompute native 1024 conditioning and check exact source tensor parity. Decode the matched baseline to raw geometry in the established final_shape_decode memory scope, compare counts and both depth layers in all four views. Only then change conditioning resolution to 1536 on the exact same already-processed image, preserving high coordinates, original noise, flow settings and shape decoder. Save alternative condition/latent and raw depth maps, control drift, device memory. This is an out-of-distribution conditioning granularity test, not a claim of extra information or an established fix. Fixed high support might preclude recovery; failure does not rule out low-shape/conditioning limitations.

A failed baseline gate publishes a blocked diagnostic outcome rather than spending credits on the alternative; there is no GLB. A genuine failure keeps its claim and status. No blind retries.

## Run locally

    cd D:\GraduationProject
    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    $env:CUDA_VISIBLE_DEVICES = "-1"
    .\venv\Scripts\python.exe -m unittest discover -s tests -q
    .\venv\Scripts\python.exe -m tools.cavity_test3 cpu
    Remove-Item Env:CUDA_VISIBLE_DEVICES

Upload cpu-test3.zip if the CPU baseline gate fails. No GPU is required for 3A. A known existing Test 1 local geometry-depth reader is reused; if absent, g++ compiles the same source.

## Isolated endpoint

Wait for the exact new branch SHA image build and tests to succeed. Use the existing Test 2 diagnostic endpoint only, whose deployment and receipt are retained under output/cavity-test2. Set image ghcr.io/amrnabil12/spatiala-trellis2:sha-<full HEAD>, commit_id=<full HEAD>, SPATIALA_CAVITY_TEST3=1, SPATIALA_CAVITY_TEST2=0. Retain the other existing flags, GPU RTX 6000 Ada, active 0/max 1, same network volume and storage quota, 1800s timeout, private HF credentials. Production endpoints are not changed. The worker verifies source identity, budget, GPU and runtime provenance.

    $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS = "1800"
    .\venv\Scripts\python.exe -m tools.cavity_test3 submit

Load the RunPod API key into the local environment privately or use the existing .env; use the established runpod AWS profile. The helper submits exactly one job and automatically downloads hash-verified artifacts, including any blocked diagnostic report. On local interruption or timeout use only:

    .\venv\Scripts\python.exe -m tools.cavity_test3 resume

Upload output/cavity-test3/<attempt>-test3.zip, which includes the local CPU archive. The normal worker loader still initializes the existing cached model bundle (including unused models); no unused inference stages execute. We avoid modifying the loader or numerical algorithms. If source evidence is missing, preflight refuses; retain it rather than submitting a new full generation. If a submission response is uncertain, reconcile the receipt/claim and do not resubmit.

## Interpretation

Inspect source parity first. A blocked outcome cannot support a causal conclusion. An improved alternative raw cavity with stable control regions demonstrates sensitivity to high-stage conditioning at fixed support and noise. It is not yet a production improvement, nor proof that source resolution was the original sole cause. If the alternative changes the entire housing, registration or controls, interpret as a geometry change rather than recovery. No-hit is reported separately from recessed finite surfaces. The CPU excision may expose backing surfaces but cannot prove watertightness or valid walls. If neither alternative helps, investigate low-resolution sparse/shape support and learned decoder priors separately. Remeshing requires its own matched pre-remesh replay; it is deliberately not altered here.
