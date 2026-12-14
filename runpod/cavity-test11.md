# Test 11 — component-aware dual-contouring feasibility

## Motivation

Test 10 (dc066fd8f7c447988662bd60ce81bf88 / 055647b5ff874bd79aac37613271d0bd) completed: 35/35 indexed artifacts verified; all 18,835 original-band and 535,067 narrow-band nonmanifold edges join face-adjacent cells, have four distinct quad contributions, and have strict checkerboard shared-face signs. Controls had zero checkerboards. Shared face determinants D=f0*f2-f1*f3: original 8,719 positive, 10,116 negative, zero ties; narrow 269,821 positive, 265,244 negative, two ties. A face-only decider is not enough to determine the local cell's contour components. Test 10 saved only four shared-face values, not the other cell corners.

## Test

Reuse full Test 2 high latent and validated raw/decoder-fill gates; compare bands 1 and .5, project=0, on one immutable fresh pre-remesh source. Keep native remesher unchanged. Reproduce Test 10 full edge incidence, native quad attribution, and shared-face lookup. Query all eight exact native grid values for every unique cell incident to a defective edge. Validate each shared face matches both cell stencils exactly. Use consistent global face corner ordering and bilinear asymptotic-decider pairings (D>0 pairs crossing edges 0–1 / 2–3; D<0 pairs 0–3 / 1–2). Build cycles of crossing cube edges by face pairings. Verify degree two at every crossing. Compare labels of the two arcs on each side of each defective shared face.

Three outcomes: both sides separate arcs; only one separates arcs; neither separates (two parallel arcs still share both component vertex endpoints). The latter requires explicit distinct edge/arc representation or another extractor; simple per-component vertex splitting does not suffice. Mark zero-corner cells unresolved, count exact determinant ties and test the opposite deterministic tie rule. Save all affected unique cell coordinates, corner values, local cycle labels, paired cell rows, determinants and classifications in *-cell-stencils.npz. No mesh repair or replacement extraction is attempted. This is a feasibility gate for a later component-aware mesher, not a claim of geometric manifoldness. Face-contour cycles do not resolve all possible trilinear interior configurations. No simplification, texture, UV or GLB. Keep 48 GB sampled monitor, 60M face, 1.5M defect, 3M cell and evidence budgets. No full-mesh dumps.

## Run

    cd D:\GraduationProject
    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    git rev-parse HEAD
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\venv\Scripts\python.exe -m unittest discover -s tests -p test_cavity_test11.py -v
    .\venv\Scripts\python.exe -m tools.cavity_test11 verify
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

Expected 13 tests, including all 256 binary corner configurations with both tie rules. Do not submit until CI/image build and local validation succeed. Existing isolated endpoint 4isntrues2dcjp: use SHA image and matching commit_id; SPATIALA_CAVITY_TEST10=0, SPATIALA_CAVITY_TEST11=1; earlier diagnostic flags disabled and SPATIALA_CAVITY_TRACE=1; other settings unchanged, RTX 6000 Ada, active 0/max 1, same volume 2eqou34alb, quota 24000000000, timeout 1800 seconds, existing HF credentials. Retain all source artifacts and receipts.

    $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS="1800"
    .\venv\Scripts\python.exe -m tools.cavity_test11 submit

If interrupted, never resubmit:

    .\venv\Scripts\python.exe -m tools.cavity_test11 resume
    explorer.exe .\output\cavity-test11

Upload *-test11.zip. Expected outcome matched_dc_component_feasibility_completed and complete True. Native full-cell query, runtime, storage overhead, and CI have not yet been verified. This does not resolve learned closed cavities or prove a production extractor.
