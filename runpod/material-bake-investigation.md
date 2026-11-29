# Material bake investigation: job 20aa0acb0ae7

The failed job's diagnostics identify missing sampling support, rather than
nonfinite texture decoder values or zero opacity. No raw tensor checkpoint was
retained by that worker, which shut down after failure. The findings below use
the supplied stage logs, the actual source path, and executable regressions;
they do not claim a replay of that job's intermediate tensors.

| Stage | Observed output | Interpretation |
| --- | --- | --- |
| Inference | Seed 42, decoded resolution 1536 | No resolution fallback in this run. |
| Material decode | 67,137,090 voxels; 0 nonfinite; 0 out of bounds | The earlier LayerNorm corruption is not present in these diagnostics. |
| Raw PBR range | RGB approximately -0.063 to 1.018; alpha 0.985 to 1.008 | Small decoder overshoots are clamped. The 32,804,857 clamped voxels do not mean that many missing samples. |
| Geometry decode | 186,925,130 faces | This is the actual decoded surface. |
| Pre-export simplification | 2,679,748 vertices; 16,634,107 faces | CuMesh changes positions and connectivity; texture voxel coordinates stay fixed. |
| Remesh and final simplification | 71,742,400 then 1,921,926 faces | These operations are separate from the material source. |
| Bake | 5,268,643 covered texels; 106,322 initial misses; 1,875 unresolved | The old retries could not define material at every projected surface point. |
| Opacity | 0 zero-alpha samples; 0 opacity-reweighted samples | Opacity weighting was not the explanation for this failure. |

The recorded failing source triangles span several voxels. Three example
projections lie near their triangle edges and one is interior. Their positions
are finite and barycentric weights are approximately valid. They are triangles
from the already reduced mesh, not the original decoded faces.

## Broken correspondence

The source path was:

1. Decode FDG geometry and a material field sharing its sparse voxel structure.
2. Simplify geometry to the example's 16,777,216-face limit.
3. Build the "original" material BVH from that simplified geometry.
4. Project UV texels onto this BVH and sample the unchanged regular voxel field.

Step 2 moves vertices while step 3 discards their decoded voxel identities.
Projection can therefore land on triangles that cross empty parts of the sparse
field. Retaining a reference before hole filling alone did not fix this earlier
simplification boundary.

There is also a representation boundary before simplification: FDG vertices
are displaced relative to their integer voxel coordinates, with a configured
margin of 0.5. A surface point is not necessarily inside a nonzero eight-corner
interpolation kernel. Sampling a legitimate surface at a kernel boundary can
return zero even when all of its originating material voxels are available.
The old sparse sampler silently turned this absence into black. The validity
gate exposed it; increasingly elaborate position probes did not restore the
lost source correspondence.

## Corrected path

`material-sampling.patch` retains `vertex_voxel_coords` in the FDG decoder. It
only attaches metadata; it does not change the neural computation. The server
retains the original vertices, faces and voxel identities **before** calling
`simplify`. The geometry face limit, remeshing and UV unwrapping keep their
existing behavior.

`material_source.py` builds a separate BVH over the decoded surface. Exact
zero-area primitives are excluded from this read-only material reference because
their closest-point projection is undefined; this does not edit output geometry.
The BVH selects a source face. Its closest-point barycentrics are calculated
with double-precision cross products to avoid the native float32 Gram
determinant's cancellation on thin triangles.

`material_baking.py` first uses the normalized eight-corner material query.
Where it lacks support, it gathers the three original voxels identified by that
decoded face and interpolates their complete PBR values using the source-face
barycentrics. Coordinate lookup handles different texture row orders. This is
an explicit piecewise-linear material definition on the decoded surface, not
a search for a nearby color or an attempt to classify black pixels.

The displayed-surface retries, seven-anchor search and normal probes are removed.
Opacity-aware RGB, valid black/transparent values, physical channel bounds and
UV margin padding remain. Nonfinite decoder values, invalid geometry/projection,
and missing voxel correspondence fail with their producing stage identified.
Unsupported-coordinate examples also reach the client error now.

## Validation and remaining measurement

Regressions cover a deformed surface with zero regular-grid support, reordered
voxel rows, a nearby surface with a different color, opacity, legitimate black,
thin triangles, triangle interior/edge/vertex closest points, and retaining raw
references while the working mesh changes. CPU and local CUDA results are checked.
The patched exporter and pipeline metadata propagation are exercised as well.

The full decoded BVH uses more GPU and host memory and takes longer to build than
a BVH over the reduced mesh. It avoids a full raw-mesh CuMesh connectivity pass;
the BVH and geometry simplifier remain separate. The material BVH is built only
after remeshing/UV work finishes, avoiding overlap with their native allocation
peaks, and released after projection. Constructor validation and
projection run in bounded batches. Build time, available VRAM, geometry counts,
material bounds, direct misses, source-face samples and unresolved counts are
logged for the next 96 GB RunPod run. Actual peak memory and visual output have
not been measured locally at the reported 186.9-million-face size.

This establishes a supported material definition for finite decoded faces with
matching material voxel identities. It does not guarantee that a generative
model will predict correct geometry or colors for every image.

## Follow-up: job a1a77177dc13 and geometry restoration

The next run used image revision `b21f7ee` on a 94.97 GiB RTX PRO 6000. It
completed, but the user's visual review found eye/mask openings and an upper-lip
spot. Its bake report contained 5,267,703 covered texels, **zero primary misses,
zero source-face fallback samples, zero zero-alpha samples, and zero unresolved
samples**. The source field was finite and its channel bounds matched the earlier
run. Consequently, none of the new source-face interpolation was exercised in
this result, and missing sparse samples do not explain its remaining spot.

The actual downloaded GLB was inspected with independent local OpenGL renders:
base color without lighting, neutral geometry, metallic, roughness and face
orientation, with backface culling both enabled and disabled. A geometric ray
check confirmed the spot:

- At the dark upper-lip pixel, world position was approximately
  `(0.029004, 0.015136, -0.131662)`.
- Adjacent visible lip pixels were near `z=0.249`.
- None of 37 nearby front-surface triangles contained the ray's XY position in
  double-precision barycentric tests. It passes through a real front-surface gap
  and sees dark geometry behind it. Disabling backface culling did not remove it.

This distinguishes a geometry opening from a black color assigned to the lip.
It does not establish the cause of every dark pixel in every input. Exact-position
welding found 165 boundary edges and 59,483 edges with more than two incident
faces. A screenshot alone cannot distinguish these topology problems from
material boundaries or rendering differences.

The prior patch's deferred decoder hole filling was a deviation from Microsoft's
geometry sequence. The corrected sequence restores decoder `fill_holes()`
**before** the example's face-limit simplification, keeping its original default
arguments and the upstream exporter geometry operations. The uncapped material
reference is recorded separately before that fill. No character-specific mesh
patch is applied to the downloaded model.

Before the native pass, the decoder releases completed sparse decoder objects,
clears the shape/texture inputs' reconstructable spatial caches, collects unused
Python objects, and releases unused PyTorch CUDA cache. Only memory lifetime
changes; decoded coordinates, attributes and neural operations are retained.
This avoids retaining convolution workspaces during raw-mesh connectivity, the
stage that exhausted memory in earlier logs. The next production run must still
measure peak memory and the visual effect of restoring the operation order.

The unlit base-color render does not show the broad facial darkening of the
user's lit Unity screenshot. The GLB base-color factor is white and opaque; no
exporter tint was applied. Microsoft's own PBR renderer converts its base color
to linear light before shading (`gb_basecolor ** 2.2`), so an extra export gamma
or brightness boost is not justified. The existing supported, opacity-aware
material sampler stays in place. Lighting and generated source colors must be
assessed separately from demonstrated sampling gaps.
