# Test 17B — remote native simplification, no inference

Local Test 17 preflight found CUDA but no CuMesh package. Do not install or rebuild local CUDA extensions. Test 17B uses the pinned native extension on the same isolated Ada48 endpoint. The separately supplied Spatiala-Test17B-fixtures.npz is 378604 bytes, SHA256 207ae89c1e73c40a31fd1f0f35e6dfe3fe98e6a6a5cbbddae67c6b0a284b0a38. Both input arrays match the validated Test 17 CPU preparation exactly: original 14114 vertices / 27744 triangles / 126 fixtures / 145 components; narrow 14230 / 28000 / 128 / 130. Full Test 13 capture index and array identities were checked during regeneration. The worker re-audits closed edge, welded and vertex-link topology, fixture signature and quality, then invokes six independent native simplifications (75/50/25% targets per band) with the original threshold schedule and 128-step limit. Report topology and sampled nearest-surface distances, retain every nonempty output mesh. No inference/model initialization, decoding, remeshing, UV, textures, or GLB. The input field outside the selected two-cell stencils is synthetic positive padding; no claim about full motherboard topology, collision-free simplified mesh or continuous Hausdorff distances. No production modification.

Download the exact fixture package into Downloads, retain all existing local files, pull the isolated branch. Run:

    cd D:\GraduationProject
    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    git rev-parse HEAD
    .\venv\Scripts\python.exe -m unittest discover -s tests -p test_cavity_test17b.py -v
    .\venv\Scripts\python.exe -m tools.cavity_test17b verify

Expected nine unit tests and both closed baseline checks. The verify command does not need CuMesh or CUDA. Do not submit until image build and local validation succeed. Existing isolated endpoint 4isntrues2dcjp: use SHA image and matching commit_id; SPATIALA_CAVITY_TEST13=0, SPATIALA_CAVITY_TEST17B=1. Earlier diagnostic flags remain disabled, SPATIALA_CAVITY_TRACE=1; keep Ada48, active0/max1, same volume, quota24000000000, timeout1800s, other settings unchanged.

    $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS="1800"
    .\venv\Scripts\python.exe -m tools.cavity_test17b submit

The client stages and verifies the small fixture file automatically. If saved elsewhere, pass --fixtures with its actual path. If interrupted, never resubmit:

    .\venv\Scripts\python.exe -m tools.cavity_test17b resume
    explorer.exe .\output\cavity-test17b

Upload *-test17b.zip. Expected outcome matched_native_simplification_completed and complete True; topology_passed can be false. GPU execution and full CI not verified at implementation time.
