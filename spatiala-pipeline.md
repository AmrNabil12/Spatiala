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

`runpod/server.py` loads `microsoft/TRELLIS.2-4B` through `Trellis2ImageTo3DPipeline.from_pretrained()` and retains its configured residency behavior. It freezes texture decoder weights for inference so FlexGEMM selects its forward-only cache. Upload decoding preserves image dimensions. It calls upstream `pipeline.run()` with the selected seed, pipeline and image-preprocessing choice, using the upstream adaptive token budget for every route. A 1536 cascade request may decode at a lower grid while remaining on the 96 GB route; the actual decoded resolution is logged.

The upstream runtime performs image conditioning and background removal, sparse-structure sampling, shape sampling, texture sampling, geometry decoding and material decoding. Cascade pipelines use a low-resolution shape stage before the higher-resolution stages. There is one serving path; no character-specific masks, forced precision changes or alternate low-memory exporter is selected.

The checked-in runtime source matches Microsoft revision `75fbf0183001ed9876c8dbb35de6b68552ee08bd`. The image applies three source-hash-checked workspace changes: it releases finished neighbor-coordinate tensors before inference triangle construction, releases the promoted FP32 LayerNorm input before the output cast, and returns unused PyTorch cache to the driver immediately before native hole filling in low-VRAM mode. The model operations, precision, geometry calculations and ordering are preserved. Native CuMesh processing remains upstream; material support checking and padding are described below. All cascades retain the upstream token-budget default (`49152`), including adaptive reduction for the dedicated 1536 route. The worker logs the actual decoded resolution.

The worker offers opt-in stage/memory profiling with `SPATIALA_MEM_PROFILE=1` and clears chained exception frames during failed-job recovery. These serving diagnostics leave the model source and default generation settings unchanged. See the [worker diagnostics](runpod/README.md#diagnostics) for capture and dedicated-worker replay instructions.

## 4. Export geometry and materials

Microsoft's decoder performs its original hole filling. The worker follows the upstream example's `mesh.simplify(16_777_216)` step, then calls the installed `o_voxel.postprocess.to_glb()` with the requested texture size, decimation target and remesh settings. Remeshing defaults to enabled, matching Microsoft's example.

The exporter handles geometry cleanup, remeshing, simplification, UV unwrapping, projection, FlexGEMM material sampling, channel clipping and GLB material construction. A source-hash-checked overlay replaces Telea inpainting of empty atlas space with nearby covered samples, using one donor for base color, alpha, metallic and roughness. Padding writes only uncovered texels. For `1536_cascade` requests, including those decoding at a lower grid, a separate support check preserves directly supported samples, including genuine black values. A sample with zero interpolation support retries the displayed surface, then searches within four voxels for decoded material. Residual misses stream the entire decoded voxel field in small tiles, choosing the closest donor to either surface position and logging coordinates and distance. Empty fields or nonfinite material still stop export. Recovered material is an estimate and can cross thin surfaces or material boundaries. Coarse-mip bleeding between closely packed islands remains possible.

GLB export uses a temporary file and atomic replacement. Completed results are downloaded into timestamped folders under `output/`, alongside the submitted input. Models and caches are excluded from Git.

## 5. View and control the model

`pipeline/unity.py` atomically stages GLBs in `unity_export/`, writes `.open_request`, launches or reuses the full-screen Windows player (with an Editor fallback for older projects), and waits for a `.model_loaded` acknowledgment before starting the gesture bridge.

The default project is [UnityViewer](UnityViewer/README.md). Override `UNITY_EDITOR_PATH` for nonstandard Unity installations. An external `UNITY_PROJECT_PATH` needs the matching viewer scripts and stage assets. Each request identifies the target project, absolute GLB path and a unique request ID. Only a matching confirmation starts tracking. An import error or a timeout leaves the downloaded GLB available for retry.

`hand_gesture_bridge.py` uses MediaPipe and the laptop webcam to send JSON view-control packets to `127.0.0.1:5055`. It includes rotation, pan, two-hand zoom, axis selection and discrete controls. The gesture recognizer model downloads on first use into the ignored `weights/` directory. Gestures control the view and do not invoke generation or modify mesh topology.

The viewer draws axis controls and sends their current bounds and selection to the background tracker. Closing the viewer releases the webcam. Use `--no-gestures` to open Unity without the bridge. Use `--no-unity` to generate/download only.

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
