# CUDA memory investigation integration

This integrates the supplied `Spatiala-OOM-investigation` bundle: its full
`spatiala-oom.patch`, optional worker probe and replay harness, plus explicit
mesh-assembly profiling based on the incident traceback. Private input images
and locally collected profiles are not committed.

## What the actual log establishes

Job `f0f45aa82f3f` ran image revision `791af7c` on an RTX 4090 reporting 23.52 GiB.
The traceback ends at `flexible_dual_grid_to_mesh`, line 261, while constructing
mesh triangles in the shape VAE decoder. The allocation requested 768 MiB, with
135.75 MiB driver-free, 22.62 GiB allocated by PyTorch and 301.33 MiB reserved
but unallocated. The reported free and reserved-unused amounts together are
less than the request. This is evidence of insufficient available capacity at
that operation; it does not establish fragmentation as the primary cause.

This happened before texture VAE decoding and texture baking. The requested
2048 atlas size is first consumed by the later GLB exporter and cannot explain
this earlier allocation for an otherwise identical request. The HTTP stage
`diffusion_inference` previously covered inference, both decoders and assembly.

The report had no actual GPU replay. Its confirmed CPU findings were:

- At the 1024 cascade floor, a synthetic 50,000-coordinate workload still reaches
  the high-resolution sampler with budgets of 49,152 and 8,192. Lowering that
  budget alone does not enforce a cap at 1024. Those are fixture counts, not the
  knight's measured token count.
- A wrapped allocation exception can hide the OOM from the old classifier and
  retain tensors through its inner traceback. Repeating the bundle's experiment
  locally reproduced 16,777,216 retained bytes before cleanup versus zero after
  traversing and clearing the exception chain. This addresses recovery after a
  failure; it does not lower the first job's peak allocation.

## Integrated behavior

`server.py` classifies chained allocation errors, clears inner traceback frames,
tries every model offload even if one fails, resets the shape decoder's temporary
low-memory flag after failure, and rejects further work if recovery failed.
Synchronous and queued failures include a stage hint.

`memory_probe.py` is enabled only with `SPATIALA_MEM_PROFILE=1`. It records stage
entry/exit, inclusive nested peaks, model residency, effective attention dispatch,
conditioning shapes, cascade coordinates, VAE calls, mesh assembly and export.
At the first observed OOM it attempts to save a memory summary, allocator
snapshot, live-tensor metadata, traceback and GPU process listing. Hooks and
temporary wrappers are removed after the job. Profiling synchronizes CUDA and
adds overhead; use an unprofiled comparison for timing.

The 109 vendored Microsoft runtime files remain unchanged and hash-verified.
No resolution, precision, sampler, geometry, texture, allocator or GPU-tier
setting is changed by default. The replay harness's `--inference-mode` option
is an explicit experiment, not a production fix.

## Capture the next normal request

After the new image is published, set this **on the RunPod worker** and redeploy:

```text
SPATIALA_MEM_PROFILE=1
```

Optional: set `SPATIALA_MEM_DIR=/runpod-volume/oom-profiles` to collect profiles
outside job folders. Otherwise asynchronous jobs write to
`/runpod-volume/jobs/<job_id>/profile-<id>/` with the usual persistent-storage
setup. Sync requests use the persistent jobs directory's `profiles` folder.
The worker logs the actual directory. Preserve the failed job's exact submitted
image; if Gemini was enabled, use its saved enhanced image for comparison.

Run the existing client with the same image, pipeline, seed and export settings.
Enable `SPATIALA_MEM_PROFILE=1` separately on the client only if input/enhancement
size logging is also needed. Retrieve the profile from the worker's persistent
storage. Unset the worker variable and redeploy to disable profiling.

## Dedicated-worker replay

Run this only in a dedicated GPU process with cached/access-authorized weights,
not alongside a serving process holding another copy of the model:

```bash
python /app/repro_oom.py /runpod-volume/exact-upload.png \
  --pipeline 1024_cascade --texture 2048 --seed 42 \
  --out /runpod-volume/replays/baseline
```

Use `--repeat 3` for repeated jobs, `--unprofiled` for comparable overall timing,
or `--verify` to check three jobs against the loaded engine's initial memory
baseline. `--matrix` runs multiple paid GPU experiments and additionally needs
an explicitly supplied `--clean-image`; it never runs automatically. See
`python /app/repro_oom.py --help` for the controlled candidate options.

The harness writes per-job results, stage CSV files and a comparison CSV. Its
GLB checks establish that mesh and textures exist, not visual equivalence.
There is no measured GPU before/after result establishing that these changes
resolve the first-job mesh-assembly OOM. The next capture supplies the memory
lifetime and coordinate counts needed to choose a targeted remedy.
