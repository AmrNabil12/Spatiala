# Test-image geometry investigation

The fix/queue-migration-validation branch is based on the 34.75 GB successful revision 4ddd9ad. The screenshot is a blocking quality concern, but raw and final GLB bytes are not available in the profile. This revision implements plan steps 2 and the review-only structural gate. It does NOT claim to reconstruct the skull yet. Do not merge to main.

## First controlled job
Set SPATIALA_GEOMETRY_AUDIT=1 and SPATIALA_GEOMETRY_GATE=0 for normal downloadable test artifact, or set GATE=1 to quarantine the GLB and never publish a successful manifest without human review. Audit mode also quarantines structural failures even when GATE=0. Keep all existing settings: 48 GB tier, 45 GB cap, adaptive 1408, 2048 texture, seed 42, 2M faces. No change to memory optimizations, weights, material recovery or UV padding. SPATIALA_GEOMETRY_VIEW_SIZE defaults to 512 (128–1024). Audit has CPU runtime cost and can use substantial host RAM; it guards estimated host memory and writes only compact compressed six-view two-sided and front-face depth arrays. No extra GPU raster allocation. The fixed camera bounds are +/-0.6 world units, not an automatically inferred skull ROI. Use depth arrays to identify lost hits and winding differences; no visible rendering guarantee.

A raw shape mesh, B pipeline fill, C initial simplify, D exporter fill, E remeshed (if enabled), F final simplify, G reloaded GLB with inverse exporter coordinate conversion and exact-position UV weld. Each records hashes, invalid/degenerate faces, edge incidence, winding, loop perimeters/bounds and depth changes. Full duplicate/component checks run only F/G. Raw stages report index topology; exact welding is only G. A closed mesh may still have missing skull surface.

Download the attempt's geometry-quality.json and *-depth.npz alongside memory profile and GLB. The audit compares consecutive stages plus B-to-G. GATE=1 writes review.glb and FAILED_QUALITY rather than a completion manifest (even if structural checks pass, because no approved matched reference exists). REQUIRE_CLOSED=1 is only for objects explicitly known to be closed. Intentional open boundaries are not treated as universal failures. Do not use a blanket hole-filling threshold.

Optional SPATIALA_GEOMETRY_CHECKPOINT=1 reserves persistent quota before saving exact pre-export positions, faces, coords, attrs and parameters in frozen-export/. It is OFF by default; 20 GB volume may be insufficient. No checkpoint is silently substituted or skipped if enabled. Keep diagnostic downloads compact and do not duplicate large arrays onto network storage without quota.

## Next decision, from evidence
If A is already defective, compare frozen latent/subdivision fields and matched local stock decoder computations. If C/F introduces the opening, change only demonstrated simplifier behavior. If E introduces it, rebake exact frozen export with no-remesh / band / projection controls. If final boundary is unintentional, design a localized curvature-constrained patch and test material support. These repair/reconstruction algorithms and native real-data parity are NOT implemented by this diagnostic revision because the defect's earliest stage is unknown. A visual reference and matched ROI are required before approving quality. Do not seal intentional gaps or invent a skull surface.

## Offline inspection and frozen rebakes
Build the small CPU raster on Linux/WSL:
```bash
g++ -O3 -std=c++17 -shared -fPIC runpod/geometry_raster.cpp -o runpod/geometry_raster.so
python -m pip install numpy scipy trimesh pillow
python -m runpod.geometry_inspect ./knight-inspection --glb ./knight-optimized.glb
python -m runpod.geometry_inspect ./downloaded-attempt
```
The latter command creates PNG depth views for each stored stage. Red means a surface visible two-sided but not at the same depth with front-face culling. Compare matched references with --reference /path/to/G_glb-depth.npz and optional --roi pos_z x0 y0 x1 y1. These are geometric views, not textured beauty renders. Same transforms and view size required.

If checkpoint enabled and enough space reserved, run one explicit candidate on a compatible GPU pod using the same image and volume:
```bash
python /app/geometry_rebake.py /runpod-volume/queue-jobs/JOB/attempts/ATTEMPT/frozen-export /runpod-volume/geometry-candidates/knight-no-remesh --no-remesh
```
Run baseline without flags first; other candidates may use --band 1.5 or --project 0.1 independently, never automatically. The script verifies array hashes, enforces the same memory budget, preserves requested texture/face counts, and does not create completion manifests. It does not repair raw decoder geometry or compare frozen latent fields. Actual GPU validation still required. Do not start a GPU pod just for offline inspection.

## Quality-preservation experimental revision
Evidence from af7933bf5bcf441ba054096cb3579c78: ~149M raw triangles, ~34M nonmanifold edges; initial 16.8M-face simplification accounted for 15,436 of 17,536 significant inward depth changes. Final welded mesh failed with 50,869 nonmanifold edges and 18,047 duplicate faces. No specific skull-hole origin proved. GPU peak ~34.85 GB.

Enable on 48 GB test endpoint:
SPATIALA_GEOMETRY_PRESERVE=1
SPATIALA_GEOMETRY_AUDIT=1
SPATIALA_GEOMETRY_GATE=1
SPATIALA_GEOMETRY_AUDIT_LEVEL=surface
SPATIALA_GEOMETRY_INITIAL_MODE=guarded
SPATIALA_INITIAL_FACE_TARGET=33554432
SPATIALA_GEOMETRY_COST_START=1e-9
SPATIALA_GEOMETRY_COST_MAX=1e-8
SPATIALA_GEOMETRY_FINAL_COST_MAX=1e-6
SPATIALA_GEOMETRY_EDGE_PENALTY=0.05
SPATIALA_GEOMETRY_SKINNY_PENALTY=0.005
SPATIALA_GEOMETRY_MAX_STEPS=256
SPATIALA_SURFACE_MAX_VOXELS=6
SPATIALA_SURFACE_MAX_FRACTION=0.005
SPATIALA_SURFACE_MAX_REGION=24

These are conservative experimental starting bounds, not GPU-qualified thresholds. Guarded mode cleans native duplicate/degenerate topology, then uses bounded native QEM cost steps rather than automatic cost escalation. C is compared against B; failure stops before remeshing. F is cost bounded at the original final target, using a separate ceiling (1e-6, the last threshold reached in the previous native final simplification). If either target cannot be reached at its ceiling, the job retains a cost-cap candidate depth capture and fails quality instead of escalating further. Final pre-UV cleanup welds only exact coincident positions, removes exact zero-area/duplicate triangles, splits incident nonmanifold edges without arbitrary face deletion and unifies winding. Geometrically nonmanifold edges after exact position welding still fail. No blind filling or small-component deletion added. The existing material support and UV logic are unchanged. Stage C/D/E/F/G symmetric depth checks compare to B; missing stages fail. Fixed views and QEM are not proof of topology or semantic fidelity; no guaranteed skull reconstruction. Guarded path currently requires remesh; no-remesh remains a separate baseline experiment. Optional INITIAL_MODE=raw bypasses initial simplification after cleanup, but can exceed 45 GB during native BVH construction, not recommended on 48 GB without separate capacity qualification. Native peak sampling is imperfect; guard checks observed budget at step boundaries, cannot preempt native allocation. All modes preserve adaptive resolution, decoder precision, user texture size and target. No automatic retries or lowered quality. If cost/geometry guard fails, inspect report before deciding any next candidate, do not raise costs blindly. Large early stage audit uses depth and hashes only in surface mode; F/G full topology checks remain. No guarantee that changes to upstream native wheel beyond the deployed cached image preserve behavior; validate actual GPU.

Before loading weights, experimental workers run a small native CuMesh canary exercising redundant-face cleanup, the exact installed simplify_step API, edge repair and orientation. Failure stops before diffusion. The synthetic canary establishes API compatibility, not real-model geometry quality.

## Direct reference remeshing (after cost-cap failure)
Job 4a7be558b3534e65a7b725d81066d898 on 155388d: initial simplification stopped at 131,174,599 of 149,606,890 faces with a 1e-8 cost cap, and 410 significant inward depth changes versus 15,436 in the legacy attempt (not equal-face-count). Valid quads 74,441,935, missing corners 3,329, hash mismatches zero. No GLB. Do not raise the initial cost cap.

Set SPATIALA_GEOMETRY_INITIAL_MODE=direct (new default for preservation mode), SPATIALA_REMESH_CHUNK_ROWS=262144. Retain all other quality flags, texture size, resolution, target, final cost limit and 45 GB budget. Direct mode removes the initial decimation target entirely, but still does conservative native duplicate/degenerate cleanup after existing pipeline hole fill. It skips the redundant exporter CuMesh source copy and repeat hole fill. Uses full native CuMesh BVH with original face IDs for remesh and material projection. Bounded refinement evaluates every child, offloads accepted coordinate chunks to host, then assembles once. Corner UDF/projection and quad connectivity are chunked. Native grid hash and BVH allocations remain global, with conservative preflight estimates and sampled memory guard; these are not hard guarantees. Native BVH build time and 149M triangle peak must be validated on actual 48 GB. No lower-resolution fallback or triangle subsampling. Progressive final simplification checks 75/50/25% face-count milestones against original remeshed reference, saves diagnostics and aborts on loss. C and D must pass B reference before building BVH. E/F/G remain checked against B at final review. The previous guarded/raw modes remain for controlled comparison. Surface guard still cannot prove unseen surface fidelity. No promise of skull repair until visual comparison. Test image only.

Spatial incidence diagnostics now count valid dual-grid axial edge incidence 1–4 directly from the quad flags, with 16³ bins for non-manifold edges, boundaries and missing corners. This distinguishes learned intersection inconsistency from hash corruption without sorting hundreds of millions of mesh edges. Does not repair or threshold learned flags. SPATIALA_GEOMETRY_LOCALIZE=1 by default in preserve mode. Native remesher canary compares stock and chunked vertices and triangle indices on a small 32-resolution sphere before weights load. F/G also compare against E remeshed reference. If a candidate fails, inspect the saved report; do not silently relax the budgets. Full-scale native GPU memory and output quality remain unverified.


## Adaptive remesh trials and rollback final simplification
Evidence: c7bd50e46eb54fc396fc2d92a6470828 on 21866fa. Full 149,606,890 face BVH and 65,990,188 face direct remesh completed. Measured whole-job peak 25.1399 GB (texture decoder), native remesh sampled peak 23.999 GB. B/C and D depth identical; E vs B had zero inward changes and 14,226 outward/new samples at 0.02 world units; stricter six-voxel guard failed all views (47,052 outward/new samples). E->F step 53 (16,225,844 triangles) failed pos_z 0.527% versus 0.5%; F step 33 passed E-only but E itself did not pass B. No GLB.

New experimental path: reuse full original BVH for at most 2 bands by default (requested 1.0 and 0.75 ratio) and at most 4 projection fractions per band (requested 0, 0.5, 0.85, 0.95). Same resolution and same source. Compute closest positions once per band, always interpolate from immutable unprojected vertices. Each trial retains E_candidate_N-depth.npz and JSON metrics. Select first candidate passing existing original B guard; fail before simplification if none pass. This is intentionally a bounded reconstruction search, not proof of unseen geometry or guarantee of manifoldness. No complete collapse of the UDF shell by default. Material recovery and UV padding unchanged. Selected effective band/project recorded in experiments.selected_remesh. Existing request settings retained in metadata. Native canary continues to compare the underlying direct remesh kernel with stock.

Final simplifier snapshots accepted geometry in host memory, checks batches (10% reduction or 12 steps, whichever comes first), compares both original B and selected E without shifting references. On failure restore exact vertices/faces, lower collapse threshold by 4 and clamp ceiling below failed threshold. Maximum 3 retry opportunities, 256 total steps; retains diagnostics on failure. No automatic face-target increase or threshold relaxation. Final F/G structural tests remain. This can stop without a GLB if the constraints are infeasible; review and qualify on hardware.

Optional env defaults:
SPATIALA_REMESH_PROJECTION_CANDIDATES=0.5,0.85,0.95
SPATIALA_REMESH_BAND_RATIOS=0.75
SPATIALA_FINAL_MAX_ROLLBACKS=3
SPATIALA_FINAL_BATCH_FRACTION=0.10
SPATIALA_FINAL_BATCH_STEPS=12

Run with previous direct mode settings and same job input. The added trials may increase duration substantially; queue execution timeout must be considered separately. No production qualification until real output passes quality and visual review.


## Bidirectional 3D distance review (job 8102b23be82746ebacb40e2633196652)
All eight candidates failed the strict ray guard on a951441. At band .75/project .95, outward/new samples were 10,681 vs 47,052 at band 1/project 0; 40 inward/missing. Pixel-center depths B and D are exactly equal. Offline same-view 3D neighbor search matched about 88% of changed outward samples within six voxels. Cross-view nearest sampled points reduce the unresolved count further, but do not prove all changed hits harmless. Native whole-job sampled peak 25.1399 GB, full BVH 15.338 GB; no GLB.

Enable explicit SPATIALA_GEOMETRY_DISTANCE_REVIEW=1 on the existing direct-mode test worker, with SPATIALA_GEOMETRY_GATE=1 mandatory. Keep strict depth limits and all generation parameters unchanged. If all strict candidates fail, preserve the lowest worst-view changed-fraction candidate in CPU RAM. Inverse-project actual first-hit points to xyz, match against the opposite view sample cloud, and query the complete opposite triangle BVH for remaining changed samples in both directions. The original source BVH is reused; a temporary candidate BVH is built lazily, with memory preflight and observation. Same six-voxel, 0.5%, 24-pixel limits apply to residuals. Reject if either direction fails. B/D visible samples must be exactly equal before this alternate test. If accepted, this is strictly a review-only continuation; never mark the old raw depth test passed, never publish a production completion. Original strict failure remains in final gate. Progressive final simplification retains strict selected-remesh first-hit comparison, and uses the new bidirectional original reference measurement only if the raw original-depth comparison fails. F/G record the alternative evidence and continue to quarantine. No target increase, topology bypass or semantic quality claim. Alternative distance is a visible-sample check, not full Hausdorff; it can miss unseen surfaces and does not guarantee visibility, manifoldness, or intended skull reconstruction.

Cost: potentially one additional native BVH build per accepted simplification batch requiring alternative evidence. At most the existing bounded batch schedule; the true time and memory must be checked on 48 GB. No native GPU test executed in CPU CI. This may still fail before GLB, and can hit execution timeout. Keep the 45 GB guard; do not increase cap to force a candidate through.

For the long 1536 review run, the client can explicitly request a 3600-second execution policy (previously hardcoded to 1800). Set the endpoint Execution Timeout to 3600 seconds too. In local PowerShell after updating the branch, set $env:SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS = "3600" and append --timeout 4200 to generate.py (client wait, not GPU limit). Standard queue stays at 1800 unless separately overridden. The receipt records the requested policy; no automatic retry is introduced. Platform enforcement may still impose a shorter execution limit.


## Dual-reference distance review and bounded single-step reprobe
Job 691f2540beee4fefa6c7e7737db3a453 (37b5c7c): E_candidate_8 (band .75, projection .95) passed bidirectional original-reference review with 175 unmatched original samples, zero unsupported changed candidate samples, largest region 19, worst fraction .1101%. Peak 25.139871744 GB; elapsed 24m41s. Final simplification accepted 52,597,016 of 71,746,060 remeshed faces and stopped after 162 steps, one rollback; batch 12 at step 138 (47,481,728 faces) failed strict E pos_z fraction .669%, largest region 3. Offline six-view point-cloud upper bound against E at that rejected step has <=32 residuals per direction per view and largest region <=2; union per-view fraction <.1%, below .5%. This is evidence for visibility changes, not actual triangle distance or semantic equivalence.

The review-only path now evaluates both immutable B/D and E references with the same bidirectional distance test when strict ray comparison fails. A conservative point-only test counts every unresolved sample as unmatched; when that upper bound passes no triangle queries are needed. Otherwise exact native triangle distances resolve all residuals. Share one lazy candidate BVH across both comparisons; retain the immutable selected E CPU geometry and lazily construct E BVH only if needed. Release E BVH before UV, rebuild if G requires it. Strict per-view metrics remain unchanged and authoritative for final qualification; alternative review never publishes a production result. Candidate/source native allocations remain under the existing observed-memory checks, not a hard guarantee. Batch rollback reduces cost and batch length; a previous rejected cost can only be reprobed for one native step after accepted geometry has actually changed, still under the original absolute ceiling and retry/step budget. Explicit stop reason recorded. No higher output face target or threshold changes. Existing 48GB environment and local timeout policy unchanged; continue to use SPATIALA_GEOMETRY_DISTANCE_REVIEW=1 and SPATIALA_GEOMETRY_GATE=1. Hardware validation and visual skull review still required.

At the configured absolute cost ceiling, a small positive triangle reduction is no longer treated as zero progress: continue within the unchanged step cap. A zero-reduction batch with no eligible reprobe terminates. F_best_accepted also records both cumulative references.


## Per-step yield-aware cost schedule
Job ef0556fa07c84c9e84c6336a02d4a157 on c812ec9 reached 28,774,746 of the 71,746,060 remeshed triangles after 256 native steps and 24 accepted batches, zero rollbacks. Explicit stop reason step_limit. Observed peak 26,215,710,720 bytes (8.fill_holes), no OOM. Last accepted original-reference unmatched fraction <=0.1159%, largest region 19; E-reference conservative upper bound <=0.2520%, largest region 4. Both below existing .5% / 24px limits. Strict raw first-hit comparisons still fail and no GLB produced. The candidate BVH was built in every progressive audit; their total measured audit time was 902.3 seconds.

The old scheduler waited for an entire batch to reduce faces by <1%, spending 36, 36, 60, 66, 58 native steps at costs 1e-9, 2e-9, 4e-9, 8e-9, 1.6e-8 respectively. First individual low-yield steps at each threshold occurred at steps 3, 38, 75, 138, 209. Thus the absolute cap 1e-6 was never approached. Now when two consecutive native steps reduce faces by <1%, end the batch early, evaluate both cumulative references, and only on acceptance advance one factor of two within the current ceiling. At the absolute cap, do not introduce extra low-yield audits; positive progress continues until the ordinary checkpoint or step limit. Failed early batches use the existing exact rollback, quarter-cost retry, shortened batch, and bounded reprobe. No changes to the quality metric, target, absolute cost cap, 256-step limit, GPU budget or adaptive resolution. Extra per-step reduction/timing and batch-end/audit timing fields make the next bottleneck explicit. The new schedule can change collapse choices, and reaching 2M or successful final topology/UV is not guaranteed. Defaults on test worker: SPATIALA_FINAL_STEP_YIELD_FRACTION=0.01 and SPATIALA_FINAL_STEP_YIELD_PATIENCE=2 (0 disables new scheduling; default adapts to a configured 1-step batch). Keep existing gate and other environment variables. CI and actual GPU run required.
