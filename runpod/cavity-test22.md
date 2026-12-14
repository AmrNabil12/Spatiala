# Test 22 — full native-field census and extraction sizing

Test 21 user's run-20261214-161527.zip verifies 5/5 artifacts; all six reference overlap histograms match and all four connected tori pass, total 38.406 s. Largest 36,864->27,648 faces collapse time 10.156 s, 0.244277% of hypothetical brute-force bounding-box checks. Sequential Python cannot handle a 43–45M-face motherboard. Avoid further tiny synthetic decimation benchmarks. Test 22 addresses the global extraction prerequisite first.

## Method

One matched Test 2 high latent decode and fresh immutable pre-remesh source. Same two unmodified native DC calls (band 1 and .5, project=0, resolution1536). Preserve the historical strict raw and decoder-fill gates and raw depth captures. Observe native compact quad and vertex mapping; gather every referenced cell's eight exact grid values in 65,536-cell chunks; compute face-contour components using Test 11 pairing. For every emitted quad, derive the primal crossing edge from the four cell coordinates, verify four distinct cyclic adjacent cells, exact shared scalar samples and crossing labels, then assign each side the deterministic shared-face contour arc key. Count global unique primal stars and face arc incidences using fixed-width packed arrays and bounded scans. Track used crossing and component masks per cell, missing crossing edges in referenced components, zero samples, singular faces and component histogram. A conservative combinatorial gate requires unique stars, exactly two occurrences per arc, complete referenced cycles, no unused native output cells, no zero or singular corners. This is not a global manifold/geometry proof. Native omitted stars not referenced by any output cell are not inventoried.

Compute exact packed vertex/triangle sizes for the full explicit fan (C referenced components + Q crossing vertices + A unique arc vertices, 8Q triangles). Estimate a selective fan where only ambiguous sides have arc vertices, each touched quad has a crossing vertex and a fan of 4+k triangles, all untouched quads have two triangles. This alternative is unvalidated geometrically and topologically. Report memory for packed float32 vertices/int32 triangles and an oriented-edge sort buffer only; not total peak RAM/VRAM or a production simplifier. Never emit the full replacement mesh. Bound cell and quad counts to 32M each, host guard 64*N + 48*Q + 2GiB, 48GB sampled GPU monitor; no full field dumps, final simplification, textures, UV, GLB. The native source, memory budget and both count stages must pass. No production changes.

## Execution

Keep local Test12–21 patches and all evidence. Pull the diagnostic branch, run the 10 unit tests, including a complete closed synthetic six-star case and an intentionally incomplete patch:

    cd D:\GraduationProject
    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    git rev-parse HEAD
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\venv\Scripts\python.exe -m unittest discover -s tests -p test_cavity_test22.py -v
    .\venv\Scripts\python.exe -m tools.cavity_test22 verify
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

After CI/image build and local validation succeed, configure the existing isolated endpoint 4isntrues2dcjp: SHA image and matching commit_id, SPATIALA_CAVITY_TEST17B=0, SPATIALA_CAVITY_TEST22=1, earlier flags remain disabled including TEST13, CAVITY_TRACE=1; Ada48, active0/max1, same volume/quota/timeout. Run:

    $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS="1800"
    .\venv\Scripts\python.exe -m tools.cavity_test22 submit

If interrupted, use resume, not submit. Upload *-test22.zip from output/cavity-test22. Expected matched_dc_full_field_census_completed and complete True. The per-band combinatorial precondition may fail without the diagnostic being incomplete. Full native execution and CI are unverified at implementation time.
