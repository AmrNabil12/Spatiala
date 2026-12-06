# Confirmed skull gap: fixed-camera CPU stage depth trace

Enable SPATIALA_GEOMETRY_DEPTH=1 and SPATIALA_GEOMETRY_TRACE=1, SPATIALA_MEM_PROFILE=1.
Use SPATIALA_VANILLA_EXPORT=0 (neutral and double-sided tests confirmed geometry).
Keep the same Ada 48 GB tier, memory-only flag, upsample release 0, input, seed,
texture resolution, decimation, adaptive token budget and cached dependencies.
No new generation algorithm or geometric repair.

The local reference uses orthographic camera (2,3,1) looking at (0,.27,0),
up (0,1,0), scale .36, 2160 square, crop [450,1060,1050,1740].
The annotated gap is ellipse (252,301), radius (40,55) in that crop.
Before GLB export, apply (x,z,-y) to the camera projection, not to the mesh.
Native C++ rasterizer runs on CPU, samples every triangle, accepts both windings,
uses the nearest positive camera-space depth at pixel centers, no per-stage
autoscaling or GPU allocations for rasterization. Infinity is an unhit pixel.
Diagnostic face transfer batches do not change generation math.
Host vertices copied one stage at a time (cap 2 GiB), faces copied in bounded
262144-face blocks; no mesh dumps. Fixed PNG depth scale 3.2..4.0, magenta unhit,
orange ellipse, raw float32 depth (finite = hit) and ROI mask in NPZ, JSON summary.
Outputs in profile-*/geometry-depth/, automatically included in usual profile ZIP.

01 raw dual grid; 02 decoder fill; 03 initial simplify; 04 export fill (existing
native remesher input); 05 native remesh output; 06 final simplify; 07 UV unwrap;
08 final GLB (already transformed). Converter input fields hashed in events.jsonl.
The latter hashes are not a pre-conversion surface reconstruction: if gap exists
at 01, compare the latent/field inputs and investigate converter separately.
06 requires one optional CuMesh.read (conservative 96 MiB cap and >1 GiB
headroom guard); diagnostic only, skipped if budget checks fail. No other extra
CuMesh reads. Depth errors are logged, never intentional acceptance gates.
Additional CPU time and host RAM are expected; GPU memory qualification still
requires real run. A partially recorded trace is not proof of absent defects.

Local reference (Linux with g++, numpy, Pillow, trimesh):
g++ -O3 -std=c++17 -shared -fPIC runpod/geometry_depth.cpp -o /tmp/geometry_depth.so
python -m runpod.geometry_depth mesh.glb reference-depth --library /tmp/geometry_depth.so

Compare the NPZ arrays at the same pixels and camera, not only the ROI median;
the gap is localized and scalar statistics can hide it. Confirm reproduced
location on 08 before interpreting stages. Do not repair or revert numerical
operations until the first divergent stage is identified.

Local CPU verification on the original supplied welded GLB: the same rasterizer
and camera produce 408000 hit pixels in the crop, ROI 90th percentile depth
3.782991 and maximum 3.796769. Compared against the original VTK render, median
absolute depth difference 0.0000975 (99th percentile 0.002275; isolated edge
pixels can disagree substantially). The fixed reference does reproduce the
localized gap. No assertion that a later server run reproduces this input exactly.
