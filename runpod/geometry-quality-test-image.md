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
