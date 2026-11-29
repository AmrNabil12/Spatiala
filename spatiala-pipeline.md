# Spatiala pipeline

Spatiala's vision is to turn a photo into an editable 3D object, inspect it in an interactive display, and eventually prepare an approved design for fabrication. The current implementation covers **image enhancement → TRELLIS.2 on RunPod → textured GLB → Unity viewing and webcam gestures**. Hologram hardware, voice commands, AI design editing and printing are future stages.

## Current architecture

```mermaid
flowchart LR
    A[Input image] --> B[Gemini image enhancement]
    A -->|no-enhance-2d| C[RunPod client]
    B --> C
    C -->|512 / 1024 / 1024_cascade| D[24 GB worker]
    C -->|1536_cascade| E[96 GB worker]
    D --> F[TRELLIS.2 generation and GLB export]
    E --> F
    F --> G[Local output / mesh.glb]
    G --> H[Unity watch folder]
    H --> I[Unity viewer]
    J[Webcam / MediaPipe] -->|UDP view controls| I
```

`generate.py` is the command-line entry point. `trellis2_mcp.py` exposes the same remote client to an MCP host; it does not run the GPU model locally. The model runtime, worker and client are maintained together in this Spatiala repository.

## 1. Prepare the reference image

`pipeline/image_prep.py` sends the input image to Gemini's image-editing API with instructions to preserve the subject, identity, pose, proportions and material boundaries while improving clarity, lighting and background. The input's EXIF orientation is applied before upload. The provider's output is validated and saved as `input_enhanced.png` at its native size, with no extra resize or sharpening pass.

`GEMINI_API_KEY` supplies the credential. `GEMINI_IMAGE_MODEL` selects the model; the default is `gemini-nano-banana-2.1`. See Google's [image-generation and editing documentation](https://aistudio.google.com/docs/image-generation) for provider capabilities. Enhancement is a generative edit and may change details; compare the saved image with the original when fidelity is critical.

Enhancement is enabled by default. `--no-enhance-2d` submits the original directly, which is useful for controlled reconstruction comparisons. Provider failures stop the run rather than silently changing the chosen processing path. The original input is retained beside the enhanced image.

## 2. Route to the configured GPU tier

`pipeline/trellis2_client.py` chooses the endpoint from the requested pipeline:

| Requested pipeline | Worker GPU capacity | Client environment |
|---|---|---|
| `512`, `1024`, `1024_cascade` | 24 GB | `TRELLIS2_POD_URL`, `TRELLIS2_API_KEY` |
| `1536_cascade` | 96 GB | `TRELLIS2_1536_POD_URL`, `TRELLIS2_1536_API_KEY` |

The high-resolution path does not fall back to the smaller endpoint. GPU selection is configured in each RunPod endpoint; the client selects the endpoint and the worker checks reported GPU capacity. An explicit URL/key can override the defaults. The previously considered 32 GB GPU tier is not used by this configuration.

The client submits an image and parameters to `POST /jobs`, retries transient startup/network errors with the same idempotency key, polls `GET /jobs/{id}`, and downloads `GET /jobs/{id}/glb` when complete. One worker serializes GPU inference. Queue/progress metadata and finished files live on persistent worker storage when mounted.

## 3. Generate with the upstream runtime

`runpod/server.py` loads `microsoft/TRELLIS.2-4B` through `Trellis2ImageTo3DPipeline.from_pretrained()` and retains its configured residency behavior. It calls upstream `pipeline.run()` with the selected seed, pipeline, image-preprocessing choice and token budget.

The upstream runtime performs image conditioning and background removal, sparse-structure sampling, shape sampling, texture sampling, geometry decoding and material decoding. Cascade pipelines use a low-resolution shape stage before the higher-resolution stages. There is one serving path; no character-specific masks, forced precision changes or alternate low-memory exporter is selected.

Large decoder LayerNorm inputs use safe row batches through `trellis2/modules/norm.py`. This avoids 32-bit CUDA indexing overflow in the pinned PyTorch version when feature tensors exceed four billion elements. The same per-row normalization, precision and complete voxel count are retained; smaller inputs keep the original call. This fixes computation before export rather than smoothing corrupted material afterwards.

`TRELLIS2_MAX_NUM_TOKENS` defaults to **81920**. Upstream logic can select a smaller internal geometry resolution if an image exceeds that budget. The worker logs the decoded resolution. Raising this budget increases memory demand and should be evaluated on the target GPU. A 96 GB device provides headroom but does not make every input fit at arbitrary settings.

The seed defaults to **42**. It controls random sampling for comparison runs; it is not a quality setting. Hold the input, seed, model revision and export settings fixed when comparing changes. Bitwise equality is not promised across GPU architectures or dependency versions.

## 4. Export geometry and materials

The decoder runs Microsoft's `fill_holes()` before the worker follows the upstream example's `mesh.simplify(16_777_216)` step and calls `o_voxel.postprocess.to_glb()` with the decoded geometry/material volume and requested texture/decimation settings. Remeshing defaults to enabled. Material projection retains the decoded surface and its per-vertex voxel identities before both the face-limit simplification and hole filling. Its separate BVH therefore references the original decoded faces; this costs additional memory and BVH build time on the 96 GB worker. Decoder scratch caches and unused allocator blocks are released before native cleanup. Geometry cleanup/remeshing uses its separate hole-filled reference. UV generation remains upstream.

The worker image pins and corrects CuMesh's missing-distance lookup and uninitialized hole-center reduction bugs through `runpod/cumesh-correctness.patch`. These are native correctness fixes before texture projection; they do not add material smoothing or change the model's settings.

Spatiala's material bake is implemented in `runpod/material_baking.py`, connected through `runpod/material-sampling.patch`:

1. Raw PBR values, opacity-weighted RGB and explicit source occupancy are sampled together. This distinguishes missing data from valid black or transparent samples. Source values must be finite and are constrained to the physical [0, 1] range.
2. Color interpolation accounts for opacity before converting back to straight RGB, preventing transparent black neighbors from darkening visible colors. Fully opaque fields retain upstream interpolation within floating-point tolerance. Alpha is not replaced by an opaque-surface heuristic.
3. A reusable 64-bit sparse index performs normalized eight-corner lookups. If a projected point has no regular-grid support, the baker gathers the three voxels originally associated with its decoded face and interpolates their complete PBR material with the source-face barycentrics. This retains a material definition on deformed surfaces without surface/normal probes or landmark searches. Invalid decoder data and missing original voxel identities fail explicitly. UV background inpainting and edge padding remain separate from visible-surface validity. [The investigation](runpod/material-bake-investigation.md) records the observed failure and the corrected correspondence.

The patch also releases decoder intermediates before CuMesh connectivity allocation. It is applied during Docker build and checked in CI. Diagnostics distinguish source-field issues, recovery and color reweighting. Generated opaque black markings can remain, and the upstream `OPAQUE` export mode remains in use. Synthetic tests do not establish perfect image quality for every input; actual output comparisons are required.

GLB export uses a temporary file and atomic replacement. Completed results are downloaded into timestamped folders under `output/`, alongside the submitted input. Models and caches are excluded from Git.

## 5. View and control the model

`pipeline/unity.py` atomically stages GLBs in `unity_export/`, writes `.open_request`, launches the configured Unity Editor project with `SpatialViewer.Editor.SpatialViewerAutoPlay.OpenAndPlay`, and waits for a `.model_loaded` acknowledgment before starting the gesture bridge.

The Unity viewer project currently lives outside this repository. Configure `UNITY_PROJECT_PATH` and, if needed, `UNITY_EDITOR_PATH`. A fresh clone can generate models with `--no-unity`; viewing requires the existing viewer's GLB importer, watch-folder handling and matching UDP receiver. The default project location is `./UnityViewer` if no path is configured.

`hand_gesture_bridge.py` uses MediaPipe and the laptop webcam to send JSON view-control packets to `127.0.0.1:5055`. It includes rotation, pan, two-hand zoom, axis selection and discrete controls. The gesture recognizer model downloads on first use into the ignored `weights/` directory. Gestures control the view and do not invoke generation or modify mesh topology.

Use `--no-gestures` to open Unity without the bridge and `--no-preview` to hide its camera window. Use `--no-unity` to generate/download only.

## Setup and deployment

On the client:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Fill in Gemini, RunPod and Unity settings in .env.
python generate.py --no-unity examples/chair.png
```

On RunPod, use the image produced by `.github/workflows/build-runpod-image.yml`:

```text
ghcr.io/amrnabil12/spatiala-trellis2:sha-<full-commit-sha>
```

Configure a 24 GB endpoint and a 96 GB endpoint with the same image. Inject `HF_TOKEN` with access to the gated conditioning/background models and set `API_KEY` for worker authentication. The RunPod gateway can require authentication separately. Set the matching client URL/key pairs. Attach persistent storage at `/runpod-volume` or `/workspace`; startup detects it for weights, job results and kernel caches.

The image builds the runtime from `trellis2/` and `o-voxel/` in this repository. CUDA 12.8, PyTorch CUDA wheels and extension builds include Blackwell support. External CUDA libraries remain build dependencies. Weights and credentials are never embedded in the image. `.dockerignore` restricts the build context to worker/runtime source.

Push relevant code to `main` or manually dispatch the workflow to run CPU checks and build/publish a new image. For the environment-variable workflow, keep Container Image on `ghcr.io/amrnabil12/spatiala-trellis2:latest`, update `commit_id` to the published short hash (7+ characters) or full SHA, then save/redeploy and test. Startup checks the prefix against the image's full revision before services or weights load. The workflow does not redeploy RunPod automatically.

Use an immutable published SHA image tag to identify the tested revision. Startup and `/health` report `image_revision`; a `latest` worker launched before publication may still run the previous commit.

## Project scope and next stages

The maintained code here covers reference preparation, remote generation, material export, local downloads, Unity staging, gestures and optional MCP access. Training tools, dataset preparation, unrelated generator backends, standalone upstream demos and generated artifacts are outside this integration. The fork revision and included source are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Future work can build on the exported GLB:

- Add and calibrate the chosen hologram/display hardware around the Unity viewer.
- Add voice controls using the same view-control boundary as gestures.
- Add design editing with explicit design versions and preview/approval before replacing an approved model.
- Add fabrication checks for scale, watertightness, wall thickness and supported materials, followed by slicing and explicit print approval.

These stages are plans, not capabilities supplied by the current CLI or RunPod worker.
