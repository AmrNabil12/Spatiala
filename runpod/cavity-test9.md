# Test 9 — locate native topology defects

Test 8 job 18d2c7aba0ae4493acb353a579dc84bc / attempt 1931ce32470d4e6caa6ae6f29ab306ff completed. Its five narrow-band cleanup candidates failed. Edge repair reduced indexed nonmanifold edges from 142,118 to zero, but welded nonmanifold edges stayed 142,152; indexed boundaries grew to 485,824. Default fill increased welded nonmanifold edges to 212,014. Narrow-band uncleaned recessed coverage was 56.54% / 39.16% versus original 31.40% / 20.89%. Depth recovery does not establish a safe mesh. Test 9 investigates the origin of the indexed defects, not another cleanup.

## Controlled experiment

- Reuse Test 2 full high latent. One shape decode, strict raw and decoder-fill parity, same fresh pre-remesh source fingerprint for original band 1 and narrow band .5 (project 0). Preserve memory optimizations and 48 GB monitor.
- Audit pre-remesh source, native raw DC output, CuMesh.init readback, first simplification step, threshold crossings 16,777,216 / 8M / 4M / 2M faces. One continuous simplification run per band. Reproduce pinned CuMesh default simplify_step arguments: lambda_edge_length=.01, lambda_skinny=.001, thresh=1e-8; multiply threshold by ten when removal fraction <1%, until target. Extra readbacks may affect nondeterministic execution ordering, so historical parity beyond decoder fill is descriptive.
- Read every vertex and triangle for exact indexed edge incidence, winding conflicts on two-incident edges, repeated-index faces, exact zero-area faces, normalized defect densities. Full raw sort uses 24 bytes/face + 12 bytes/vertex and bounded chunk temporaries; 60M-face limit; pre-allocation host memory guard accounts for Linux available RAM and exposed cgroup limits. No large mesh dumps to volume. Final outputs additionally use Test 8 exact-coordinate welded audit and independent indexed parity check.
- Audit raw vs initialized vs successive simplification outputs. Distinguish extraction-origin defects from new/amplified simplification defects. No repair, no extra parameter sweep, no texture or GLB. Raw/large intermediate audit is indexed only, not a geometric manifoldness certificate; exact-coordinate welding is limited to final outputs. If defects already exist in DC output, investigate native extraction, not more post-cleanup. If they first arise in simplification, investigate native edge-collapse logic. Defect counts alone cannot track individual defective edges through reindexing.
- Local CPU audit parity was checked against captured Test 2 converter crop: 581,495 vertices / 1,138,957 triangles; 59,068 boundary edges, 27,520 nonmanifold edges, 57,514 winding conflicts. Crop boundaries are not global topology. No native GPU test has yet run.

## Run

    cd D:\GraduationProject
    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    git rev-parse HEAD
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\venv\Scripts\python.exe -m unittest discover -s tests -p test_cavity_test9.py -v
    .\venv\Scripts\python.exe -m tools.cavity_test9 verify
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

Expected 10 unit tests. Do not submit until image build and local validation succeed. Existing isolated endpoint 4isntrues2dcjp: use SHA image and commit_id matching HEAD; set SPATIALA_CAVITY_TEST8=0 and SPATIALA_CAVITY_TEST9=1. Keep all earlier diagnostic flags disabled and CAVITY_TRACE=1; other settings unchanged, RTX 6000 Ada, active 0/max 1, same volume 2eqou34alb, quota 24000000000, timeout 1800 seconds, existing HF credentials. Retain all source artifacts and receipts.

    $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS="1800"
    .\venv\Scripts\python.exe -m tools.cavity_test9 submit

If interrupted, never resubmit:

    .\venv\Scripts\python.exe -m tools.cavity_test9 resume
    explorer.exe .\output\cavity-test9

Upload *-test9.zip. Expected outcome matched_topology_localization_completed and complete True. Host RAM, GPU operators, and complete CI execution are not yet independently verified. Do not promote any candidate to production from this diagnostic. The learned closed cavities remain unresolved.
