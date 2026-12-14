# Test 24 — full narrow-band selective extraction

Test 23 user run-20261214-164219.zip verified 1/1 report, both patch and closed gates pass, face hashes match; one median angle differs by 7e-15 degrees. Local 12.078s. Test 22 narrow census: 22,597,064 stars, 22,553,966 component vertices, 2,027,487 touched stars, 1,070,008 ambiguous arcs, 2,140,016 ambiguous sides, projected 25,651,461 vertices / 51,389,118 triangles (924,486,948 packed bytes). These are historical estimates only; the new field is inventoried freshly.

## Method and acceptance

Use the same strict Test 2 raw decode/decoder fill gates, same fresh pre-remesh source and native narrow .5 remesh as Test 22, but skip original band entirely. Gather exact compact native cells/values/labels and native quads in chunks; release retained GPU field before CPU census and assembly. Require every emitted star unique, two occurrences per regular and ambiguous arc, all cell crossings emitted, strict nonzero field and no determinant ties. Construct component means and clipped .01 voxel inset, touched-star crossing centers, canonical ambiguous arc midpoints and deterministic projection-selected diagonals for untouched quads. Arc positions must agree within and across batches. Allocate exact sized FP32/int32 arrays after census with explicit host headroom guards. Emit all triangles; verify actual sizes, projected winding, full global indexed edge incidence/winding/zero area/repeated indices, exact FP32 coordinate uniqueness and unused vertices. Report triangle quality and matched native depth maps in all calibrated views. Retain the output NPY arrays separately on the existing volume if quota headroom permits, with exact file and raw array digests. Do not download the large mesh in evidence ZIP. No inference, final simplification or GLB. The prior decoder and its initial simplification run only to reconstruct the matched source; the selective output is not simplified. Closed edge and projection gate is not a global vertex-link or collision certificate. If strict field preconditions fail, inspect status/logs; never silently change scalar values.

## Local validation

Keep all prior local tools and evidence; pull the diagnostic branch. Run:

    cd D:\GraduationProject
    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    git rev-parse HEAD
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\venv\Scripts\python.exe -m unittest discover -s tests -p test_cavity_test24.py -v
    .\venv\Scripts\python.exe -m tools.cavity_test24_parity
    .\venv\Scripts\python.exe -m tools.cavity_test24 verify
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

The parity tool depends on the existing local Test 12–23 tools and Test 13 capture. It compares all 254 closed fixtures against Test 23, sorting exact FP32 vertices and oriented triangles to remove vertex/face order differences, and tests chunk boundaries with batch257. Do not submit if any test, parity or source verification fails. Seven new standalone unit tests cover regular/ambiguous closed fields, winding reversal, missing star, zero samples, exact coordinate duplicates and memory guard.

## Remote execution

After image build and local validation succeed, update only diagnostic endpoint 4isntrues2dcjp: SHA image and matching commit_id, SPATIALA_CAVITY_TEST22=0, SPATIALA_CAVITY_TEST24=1, prior diagnostic flags disabled and CAVITY_TRACE=1; same Ada48, active0/max1, quota24GB, volume, timeout1800s.

    $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS="1800"
    .\venv\Scripts\python.exe -m tools.cavity_test24 submit

If interrupted, use resume rather than submit. Upload *-test24.zip from output/cavity-test24. Expected outcome matched_dc_selective_full_extraction_completed and complete True; closed_edge_and_projection_gate is an independently reported boolean, not implied by job completion. Full native execution, local parity and CI have not yet been verified. No production changes.
