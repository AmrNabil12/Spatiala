# Test 8 — paired narrow-band topology cleanup

## Basis

Test 7B job 7570d509273a4a0c9e4c2a5287f754c9, attempt cec68441bb6844a7ac657e31839abb82, completed all four variants. Narrow band .5 improved short USB recessed coverage relative to original band 1 (59.01 vs 33.49%, 40.21 vs 21.23%) but had 148,641 nonmanifold indexed edges and 26,376 duplicate faces. Original had 6,018 and 2,290. Projection caused severe zero-area faces, bypass open edges. Test 8 investigates whether native cleanup can preserve the narrow-band benefit.

## Design

Reuse the full Test 2 high latent and the validated Test 7B raw/decoder-fill gates. Reconstruct once; freeze and hash fresh complete pre-remesh source. Execute two native DC passes (band 1 and .5, projection 0), each followed by original 2M target simplification. Original cleanup is a control. Capture both depth layers and whole final mesh topology at uncleaned output and after each of:
1. remove_duplicate_faces
2. repair_non_manifold_edges
3. remove_degenerate_faces

Native repair splits vertices at defective edges. Therefore additionally calculate exact-coordinate welded edge incidence, winding, duplicate-face and zero-area counts (read-only audit, never weld actual mesh). Report indexed and welded boundary networks, degree-2 components, irregular vertices. No deletion of arbitrary nonmanifold faces and no small-component removal. On narrow cleaned mesh compare separate native hole-fill limits .004 (about six voxels) and .03 (existing default), both using the same immutable post-cleanup snapshot. Assess both against uncleaned narrow and fresh original. Native fill can erase intentional cavities; it is a separate intervention, not an accepted production setting. No final texture or GLB.

Screen for zero index and welded edge/duplicate/zero-area defects, >/=5 percentage-point improvement in both short USB regions at .004 depth threshold vs fresh original, no >2 pp recess loss in any interior/through region at any calibrated threshold vs uncleaned narrow, no >2 pp net lost hit coverage, no >2% changed control pixels (hit status or depth shift >.002). These are explicit conservative diagnostic tolerances, not validated production criteria. A screen pass is necessary, not sufficient, for next full textured validation. No exact vertex-link or self-intersection proof; exact welding misses near-coincident positions. No guarantee native cleanup fixes defective connectivity.

## Run

    cd D:\GraduationProject
    git switch diagnose/cavity-preservation
    git pull --ff-only origin diagnose/cavity-preservation
    git rev-parse HEAD
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\venv\Scripts\python.exe -m unittest discover -s tests -p test_cavity_test8.py -v
    .\venv\Scripts\python.exe -m tools.cavity_test8 verify
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

Expected 10 unit tests. Do not submit until CI/image build succeeds. Existing isolated endpoint 4isntrues2dcjp: use SHA image and commit_id matching HEAD; set SPATIALA_CAVITY_TEST7B=0 and SPATIALA_CAVITY_TEST8=1. Keep TEST7, TEST3, TEST2 at 0, CAVITY_TRACE=1, other flags unchanged. RTX 6000 Ada, active 0/max 1, same volume 2eqou34alb, quota 24000000000, timeout 1800 seconds, existing HF credentials. Keep Test 2 evidence on volume and PC; keep all old receipts and outputs.

    $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS="1800"
    .\venv\Scripts\python.exe -m tools.cavity_test8 submit

If interrupted, never resubmit:

    .\venv\Scripts\python.exe -m tools.cavity_test8 resume
    explorer.exe .\output\cavity-test8

Upload *-test8.zip. Expected outcome matched_cleanup_comparison_completed and complete True. Candidate screens may all fail. Native GPU and full CI execution are not yet verified at implementation time. The experiment addresses downstream remeshing only.
