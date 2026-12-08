# Independent dual-grid ROI replay (diagnostic only)

Job 3306f3ede6ab46a28380b71957e368b2 / 5c1e50e localized the skull recess to raw
dual-grid conversion output. The same 6908-pixel region has 594 depth>3.7
pixels at raw decode, 586 after decoder fill, 1169 after initial simplification,
795 after remesh, and 870 at final export. Raw output is reproducible across runs.
The actual input fields are int32 Nx3 coords, float32 Nx3 dual vertices,
bool Nx3 intersection flags, and float32 Nx1 positive split weights.
The tracked converter matches upstream; runtime last-use release is retained.

Enable SPATIALA_DUAL_GRID_ROI=1, SPATIALA_GEOMETRY_DEPTH=1,
SPATIALA_GEOMETRY_TRACE=1, SPATIALA_MEM_PROFILE=1.
Use same 48 GB GPU, memory-only flag, upsample release 0, material recovery,
seed/input/resolution/decimation/cache. No geometry math or GPU policy change.

Instrumentation wraps the real flexible_dual_grid_to_mesh call in
runpod/memory_probe.py. After the call, while input/output tensors are still
available, runpod/dual_grid_roi.py copies bounded CPU slices, selects all
voxels along the fixed camera rays with a conservative 32-pixel halo, and
captures all native triangles whose vertices are selected. It checks full
coordinate and dual offset bounds; if limits are exceeded or assumptions fail,
reports a warning rather than silently truncating. No full mesh dump. No
additional GPU raster or GPU gather; host copies/CPU processing add overhead.
Host index table max 400 MB; selected rows max 1.5M, faces max 4M, compressed
archive max 128 MiB. Verify volume headroom before submitting. Existing memory
profile downloads include these files automatically.

Profile layout:
dual-grid-roi/converter-input-output.npz:
  row_ids int32 global voxel indices; coords int32; dual_vertices float32;
  intersected_flag bool; split_weight float32; gpu_vertices float32;
  gpu_faces int32 local indices; gpu_face_ids int64 original face row indices;
  grid_size, aabb, voxel_size, projection, rectangle, halo_pixels,
  quad_bound_pixels, source_rows, source_faces.
dual-grid-roi/capture.json: counts, archive size, revision.
geometry-depth/01_raw_dual_grid.npz: required full raw reference depth.

The offline tool implements the weighted upstream inference rule using exact
coordinate lookup, the three stock four-corner offset patterns, all-four
neighbor validity, and strict product comparison (ties select split 2).
It does not invoke CUDA or change production math. The candidate NPZ is
reconstructed independently on CPU, not a dump of GPU intermediate quad
buffers. GPU face IDs preserve original pair ordering for further analysis.
No pre-threshold decoder logits are captured; this test localizes converter
vs supplied fields, not why a neural field is wrong.

Linux CPU usage from repo:
g++ -O3 -std=c++17 -shared -fPIC runpod/geometry_depth.cpp -o /tmp/libgeometry_depth.so
python -m runpod.dual_grid_roi PATH/converter-input-output.npz PATH/01_raw_dual_grid.npz replay --library /tmp/libgeometry_depth.so

Outputs: comparison.json, gpu_roi/cpu_replay .obj/.png/.npz/.json,
quad_candidates.npz with anchor_local, axis, neighbor_local (-1 absent),
complete mask. Validate crop_vs_full_raw first. Compare oriented triangle
multisets in the rectangle, vertex deltas, depth differences, and the localized
gap, not just counts. If crop fails, inconclusive. Matching CPU/GPU geometry
with a reproduced gap supports defective input fields or limitations of the
unchanged upstream extraction rule; it does not prove a specific decoder patch
caused the field. Disagreement requires inspecting lookup/diagonal/precision
before attributing it to a runtime patch. No artificial repair or quality gate.
