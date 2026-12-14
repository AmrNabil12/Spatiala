# Test 13 — complete targeted native neighborhoods

## Motivation

Local Test 12 replay run-20261214-142431 matches the earlier CPU report exactly (4.093 s). Normalized-world explicit arc patches have zero indexed/welded nonmanifold edges, winding conflicts or zero-area faces, but only 0/78 original/narrow ambiguous faces were fully observed and only 0/3 parallel cases. Three narrow all-face endpoint coincidences remain in the float32 probe. Test 11 source contains 135,351 / 2,735,899 unique cells in the full four-star closure of all original/narrow defects respectively. Avoid a 2.7M-cell local replay until targeted complete-neighborhood validation.

## Design

Use one saved Test 2 high latent, strict raw and decoder-fill parity, fresh immutable pre-remesh source. Same two unmodified native DC passes as Test 11 (band 1 and .5, project=0), exact full defect/quad attribution and native eight-corner stencils. Retain the native sparse voxel hash. Capture every original-band ambiguous face, every narrow-band parallel-edge case, every singular/unresolved case, every prototype mean-crossing endpoint rounding-risk case (maximum absolute normalized-world float32 coordinate difference <=2e-7), and up to 16,384 coordinate-ordered deterministic selections in each nonparallel class. Samples are not random population estimates. Record selection reasons and population classification. Select all four primal-edge stars of each target face, enumerate all four incident cells per crossing, deduplicate. Verify actual active native voxels via hash and coordinate lookup; read exact original grid samples, verify scalar consistency along each target crossing and exact original cell values/labels. No BVH resampling, no field perturbation. Cap selected faces at 150k, closure cells at 1M, retain 48 GB sampled monitor, host RAM/evidence guards. No full-mesh dumps or final simplification. GPU captures stencils only.

The local CPU replay reuses already applied Test 12 module. Verify all indexed artifacts and capture identity; independently regenerate closure, component labels and arc classification, check all four crossing stars and full target face/parallel coverage. Compare component-only and explicit-arc normalized-world topology; verify expected patch boundaries, report exact-coordinate welded defects and float32 endpoint coincidences. Zero-corner cells or unresolved labels block the local reconstruction (no silent perturbation). Complete selected patch topology is not global topology, no vertex-link or collision proof, no cavity-depth/texture result. This test is not a production fix. No production changes.

## Execution

Keep local Test 12 patch and all prior receipts/evidence. Pull diagnostic branch and run:

    cd D:\GraduationProject
    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    git rev-parse HEAD
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\venv\Scripts\python.exe -m unittest discover -s tests -p test_cavity_test13.py -v
    .\venv\Scripts\python.exe -m tools.cavity_test13 verify
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

Expected 10 unit tests. Do not submit until image build and local validation succeed. Existing isolated endpoint 4isntrues2dcjp: use SHA image and matching commit_id; SPATIALA_CAVITY_TEST11=0, SPATIALA_CAVITY_TEST13=1; earlier diagnostic flags disabled and SPATIALA_CAVITY_TRACE=1; unchanged RTX 6000 Ada, active 0/max 1, same volume 2eqou34alb, quota 24000000000, timeout 1800 seconds, existing HF credentials.

    $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS="1800"
    .\venv\Scripts\python.exe -m tools.cavity_test13 submit

If interrupted, never resubmit:

    .\venv\Scripts\python.exe -m tools.cavity_test13 resume

Expected matched_dc_neighborhood_capture_completed, complete True. Then run local CPU replay:

    .\venv\Scripts\python.exe -m tools.cavity_test13_replay
    explorer.exe .\output\cavity-test13

If there are multiple capture archives, pass --source with the exact *-test13.zip. Upload capture *-test13.zip and replay-*.zip. If local replay fails or RAM is insufficient, retain and upload capture only; never rerun the GPU just for CPU replay. Native execution, full CI and actual captured selection size not yet verified. Learned closed cavities remain unresolved.
