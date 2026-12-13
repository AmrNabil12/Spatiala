# Test 7 — matched native remeshing replay

## Scope and controls

Reuse the full Test 2 high shape checkpoint (job e8a41de94ee743e88eb2cc65fb4b7b1f), at strict 1536 geometry resolution. The source must still be present on the same volume and on the local PC. No image conditioning, sparse/shape/texture diffusion, texture decoding, UVs, baking or GLB export. The existing model loader is unchanged and loads the cached bundle; only the shape decoder executes. The existing memory-only final decode scope and 48 GB device-wide monitor remain in force.

Verify the reconstructed full raw mesh and full pre-remesh input against Test 2 counts and both depth layers in all four camera crops. Reproduce the exact original pre-remesh fill/simplification/fill sequence. Stop before interventions if raw, pre-remesh or native original remesh parity fails. Historical post-simplification parity is recorded separately, not required for paired comparisons on the freshly reconstructed mesh.

One original native DC pass: band=1, projection=0. One narrow pass: band=.5, projection=0. The domain scale is recomputed by the pinned exporter formula (1536+3*band)/1536. The narrow UDF band could lose fine geometry. Reuse the original raw remesh connectivity for the projection branch; use the pinned CuMesh closest-point barycentric projection formula in bounded batches (project_back=1). This is an equivalent-formula intervention, not an independent full native remesh call. The bypass branch follows the existing no-remesh simplification/cleanup/orientation path from the same filled full mesh. Final target is 2 million faces for all four branches. Compare before and after simplification and report depth/no-hit/control metrics. Compute whole-mesh index-edge incidence, winding, duplicate-index-face and zero-area counts only on final simplified meshes; not a vertex-manifold or collision certificate. Preserve the existing native input geometry in immutable host arrays between branches. No full-mesh artifact is written to the network volume.

## Local instructions

Keep Test 4–6 patches and outputs. They are separate local-only files and do not need to be removed or committed. Pull the Test 7 diagnostic branch. Only tracked edits are rejected by the preflight; do not reset or clean local files. Run:

    cd D:\GraduationProject
    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    git rev-parse HEAD
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\venv\Scripts\python.exe -m unittest discover -s tests -p test_cavity_test7.py -v
    .\venv\Scripts\python.exe -m tools.cavity_test7 verify
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

Use existing isolated endpoint 4isntrues2dcjp only. Build must succeed before submission. Set SHA image and commit_id to the new HEAD. Change SPATIALA_CAVITY_TEST3=0 and add SPATIALA_CAVITY_TEST7=1; keep SPATIALA_CAVITY_TEST2=0 and other existing flags. RTX 6000 Ada, active 0/max 1, same network volume 2eqou34alb, quota 24000000000, execution timeout 1800 seconds, existing private HF credentials.

    $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS="1800"
    .\venv\Scripts\python.exe -m tools.cavity_test7 submit

Load RUNPOD_API_KEY privately if missing; do not paste it in chat. Helper verifies local and remote source, endpoint and revision, creates exclusive receipt, submits exactly one queue job, downloads verified profile and packages ZIP. If local polling or retrieval is interrupted, do not resubmit:

    .\venv\Scripts\python.exe -m tools.cavity_test7 resume

Upload output/cavity-test7/<attempt>-test7.zip. For a failed worker retain receipt and consult status/logs; no blind retries. A blocked baseline report is evidence and not a successful intervention. Check outcome and completeness before interpreting.

## Limitations

This test addresses only downstream cavity preservation. It cannot restore cavities already sealed in the raw learned representation. Depth metrics are local, no-hit can mean geometry outside the clip interval, and whole-mesh indexed edge statistics do not prove global watertightness, vertex manifoldness, or absence of collisions. Native GPU parity and timing have not been independently executed before the user run. Projection can collapse triangles; narrow band can underresolve surface; bypass may retain defects. No candidate becomes production-ready until full output validation, including textures, on multiple inputs.
