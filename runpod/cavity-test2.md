# GPU Test 2 — upstream cavity evidence

Matched Test 1 revision a534cc76068813285d2f5da0d19133f67ccdde5b, job f55f80a4f92a4b0c99e54c2ec55157e4, attempt 82948c35c6f047a5bcfc4af3f2213ab4. The client verifies the original input bytes, request, exact four-camera config, all 195 indexed Test 1 artifacts and raw-stage fingerprint/depth reproduction.

Only this diagnostic branch is in scope. Use the existing isolated endpoint (not either production endpoint). Update its image to ghcr.io/amrnabil12/spatiala-trellis2:sha-<full Test 2 HEAD>, set commit_id to the full HEAD and SPATIALA_CAVITY_TEST2=1. Keep all Test 1 parameters and flags, min 0 max 1, same Ada pool, volume 2eqou34alb, 1800 s execution timeout. Wait for CI and image publication before submitting. Existing Test 1 deployment.json and its evidence folder must remain available. No endpoint creation or GPU submission during implementation.

Run from repository root with the usual venv and privately configured RUNPOD_API_KEY and S3 profile. If necessary use --test1 with the extracted Test 1 attempt directory.

    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    .\venv\Scripts\python.exe -m unittest discover -s tests -q
    .\venv\Scripts\python.exe -m tools.cavity_test2 submit

A timeout or interrupted download is not permission to resubmit:

    .\venv\Scripts\python.exe -m tools.cavity_test2 resume

If CPU analysis alone fails, fix the local reader/dependency and use:

    .\venv\Scripts\python.exe -m tools.cavity_test2 analyze

Upload output/cavity-test2/<attempt>-test2.zip. The existing Test 1 retrieval checks every artifact SHA and durable manifest. The zip excludes the GLB and model caches; the GLB remains in the attempt folder. The Test 2 upstream-summary.json has a separate completeness status: the full Test 1 trace can still be incomplete due to local triangle limits.

Test 2 uses one normal matched generation, including native downstream export; it is not an early termination or synthetic GLB. The added hooks capture actual condition tensors, dense sparse logits, sparse and cascade coordinates, low/high shape latents, learned child logits/actual coordinates, seven raw preactivation channels and paired converter fields/native vertices/faces. Captures stream D2H slices and are bounded by 1.5 million ROI rows, 4 million local faces, 64 MiB per full checkpoint and the existing 256 MiB archive quota. No threshold or algorithm changes, no GPU gather or retained CUDA references. A limit/error is explicitly incomplete, not evidence that a surface is absent. The six-cell halo conservatively covers neighboring quads in the calibrated projection and clip ranges; the CPU replay is not accepted unless its local crop reproduces full raw first and second depths and its oriented core faces/depth match the real converter.

Interpretation:
- Reproduce input/conditioning/latents/raw geometry against Test 1 first. If mismatched, inspect environment, weights, cached revisions, and registration before causal claims.
- Verify pooled dense >0 signs, then per-level actual child coordinates versus strict >0 child logits, and final seven-channel flags versus real converter inputs.
- CPU converter parity on all calibrated views supports faithful conversion of the actual learned field; it does not prove that the learned representation is physically correct. Inspect shallow/recessed support and missing-neighbor candidates to select the next controlled experiment.
- If the converter parity fails, distinguish a missing ROI halo or global boundary from a native converter discrepancy before intervening.
- If the field already encodes the cap, next isolate learning stages with controlled conditioning/latent interventions using matched seeds and unchanged downstream processing.
- Independently replay the exact pre-remesh geometry to isolate remeshing's contribution in a later test. Do not disable global hole filling or remeshing as a speculative fix.
