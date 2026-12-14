# Test 7B — paired native remeshing replay

## Why another attempt is necessary

Test 7 job e396621c3a434fa9b198ad04b16e478f, attempt 80bdb65ab36e4e779539563b4d929ccb, stopped before remeshing. Runtime provenance, raw decode (11,925,957 vertices / 23,647,266 triangles) and decoder fill (11,941,116 / 23,783,826) matched Test 2. First divergence was the initial CuMesh simplification. The pre-remesh counts were 8,109,046 / 16,208,202 vs historical 8,109,022 / 16,207,874. This does not establish a specific nondeterministic mechanism. Exact historical simplification parity is unnecessary for a paired comparison on the same fresh geometry.

## Changes and invariants

- Preserve strict historical count and both-depth-layer parity at raw decode and decoder fill (existing 2e-6 depth tolerance, no hit-mask differences). Fail closed if either fails.
- Record historical counts, deltas, depth differences, and per-region changes after initial simplification, export fill, original remesh and original final simplification. These are descriptive, not gating.
- Validate the fresh complete pre-remesh vertices and indices. Freeze host arrays, record SHA-256, verify digest before each branch and at the end. Use fresh CUDA copies, not mutating the shared host snapshot. The projected branch reuses the original raw remesh connectivity and verifies the connectivity digest.
- Run the same four variants as Test 7: original band 1/project 0; narrower band .5/project 0; projected band 1/project 1 (same raw connectivity, batched native BVH query formula); existing no-remesh cleanup. Two native DC passes, one shape decode. Compare final depth to the fresh original final output and to the fresh pre-remesh source.
- New diagnostic mode, output/cavity-test7b, and exclusive submission receipt. Preserve Test 7 files and receipt. No new production settings or pipeline changes.
- No image conditioning, diffusion, texture generation, UVs, baking or GLB export. 48 GB monitor, same isolated Ada worker and source Test 2 evidence on the network volume. Load cached model bundle as before. No full-mesh artifact written to disk.

## Instructions

Keep Test 4–7 patches and evidence. From PowerShell:

    cd D:\GraduationProject
    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    git rev-parse HEAD
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\venv\Scripts\python.exe -m unittest discover -s tests -p test_cavity_test7b.py -v
    .\venv\Scripts\python.exe -m tools.cavity_test7b verify
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

Expected 12 unit tests and verified source. Wait for successful CI/image build before submitting. Isolated endpoint 4isntrues2dcjp: use SHA image and commit_id matching HEAD; set SPATIALA_CAVITY_TEST7=0 and SPATIALA_CAVITY_TEST7B=1. Keep TEST3 and TEST2 at 0, CAVITY_TRACE=1, all other flags unchanged, RTX 6000 Ada, active 0/max 1, same volume 2eqou34alb, quota 24000000000, timeout 1800 seconds, existing HF credentials.

    $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS="1800"
    .\venv\Scripts\python.exe -m tools.cavity_test7b submit

If interrupted, use resume with the new module. Never delete or reuse the old receipt or blindly resubmit.

    .\venv\Scripts\python.exe -m tools.cavity_test7b resume
    explorer.exe .\output\cavity-test7b

Upload the archive ending -test7b.zip. Expected outcome matched_remesh_comparison_completed and complete True only if all captures succeed. Blocked historical raw/decoder-fill reports remain valid diagnostic evidence.

## Limitations

This is a downstream preservation experiment, not a repair of learned caps. Whole-mesh index edge counts are not a global manifoldness or collision certificate. Local depth measurements do not establish global geometry or textured GLB quality. GPU execution of the four branches has not yet been validated; a failed native operator is possible. Historical simplification divergence is not proof of CuMesh nondeterminism, and native remeshing variability is not independently measured with repeated identical invocations.
