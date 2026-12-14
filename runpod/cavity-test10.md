# Test 10 — native dual-contouring ambiguity attribution

## Evidence and question

Verified Test 9 job 19b4765465d346bfa0d4670895932bd4, attempt ecfb5623fa7447e4acd87072c21ce06d (79/79 indexed artifacts, index db5fb7ebec41f076e68a9f7223a25f2c169bb621370efb3996b9f92eaf97a4f9). Original raw remesher: 43,006,764 triangles, 18,876 nonmanifold edges. Narrow raw remesher: 45,193,564 triangles, 535,222 nonmanifold edges. All those edges have exactly four incident triangles, no raw boundaries or winding conflicts. This suggests grid-face sign ambiguity, not proof. Test 10 asks whether four distinct native quads share a dual edge whose two source cells are face-adjacent and whose four actual shifted-UDF corner scalars alternate strictly in sign.

## Method

One strict raw-decode / decoder-fill replay from the saved Test 2 high latent. Fresh immutable pre-remesh input shared between band=1 and band=.5, project=0. Same pinned CuMesh and native operators; no changes to native calculations. A Python return-event trace observes the actual native remesh function and retains only coords, unique_verts, grid_verts, distances_vert, hashmap_vert and quad_indices. Existing runtime provenance includes the native Python remesher source hash. The extra references may increase live GPU memory during diagnostics; retain 48 GB sampled monitor. Full mesh index incidence audited independently using Test 9 and a second sorted edge scan. For every emitted triangle pair, validate exact triangle order against the four native split patterns applied to its actual quad_indices row. For every nonmanifold edge record incident triangles, distinct quad count, and multiple hits within one quad. Map each output vertex to its original cell through coords[unique_verts]. For face-adjacent pairs, query the existing native grid hash for all four shared face corners, validate returned indices against native grid_verts, read the original distances_vert tensor. No BVH distance recalculation or threshold variation. Report strict checkerboard cases and exact-zero corners separately. Include deterministic regular-edge controls; not a random population estimate. All defect edges captured, subject to explicit 1.5M defect and 60M face limits; check host RAM before both full edge audits. Evidence includes exact native values, cell coords, original edge IDs, incidence and quad count for every defective edge. No full-mesh dumps. Stop if mapping or independent incidence verification fails.

No final simplification, cleanup, diffusion, textures, UV, or GLB. This is diagnostic only. A high attribution fraction supports testing a component-aware extraction method; a low fraction requires investigation of other connectivity cases. No automatic production promotion. Field ambiguity is not equivalent to a proven manifoldness or collision-free solution. Learned closed cavities and surface thickening remain separate problems.

## Run

    cd D:\GraduationProject
    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    git rev-parse HEAD
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\venv\Scripts\python.exe -m unittest discover -s tests -p test_cavity_test10.py -v
    .\venv\Scripts\python.exe -m tools.cavity_test10 verify
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

Expected 12 tests; native return capture skips only if an external Python tracer is active. Do not submit until local validation and SHA image build succeed. Use existing isolated endpoint 4isntrues2dcjp, new SHA image and matching commit_id; SPATIALA_CAVITY_TEST9=0, SPATIALA_CAVITY_TEST10=1. Preserve all earlier diagnostic flags disabled and SPATIALA_CAVITY_TRACE=1; other settings unchanged, RTX 6000 Ada, active 0/max 1, same volume 2eqou34alb, quota 24000000000, timeout 1800 seconds, existing HF credentials. Retain all Test 2 and later evidence and receipts.

    $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS="1800"
    .\venv\Scripts\python.exe -m tools.cavity_test10 submit

If interrupted, never resubmit:

    .\venv\Scripts\python.exe -m tools.cavity_test10 resume
    explorer.exe .\output\cavity-test10

Upload *-test10.zip. Expected outcome matched_dc_ambiguity_attribution_completed and complete True. Native GPU state retention, native hash lookup and memory overhead have not yet been validated on this worker. CI pending at implementation.
