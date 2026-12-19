# Spatiala

Spatiala prepares an input image, generates a textured 3D model with TRELLIS.2 on RunPod, and opens the downloaded GLB in a Unity viewer with optional webcam hand control.

This repository combines the local application with the TRELLIS.2 runtime from [our fork](https://github.com/AmrNabil12/TRELLIS.2). The worker image builds from the source in this repository. Model weights download to RunPod storage at startup.

## Quick start

Use Python 3.10 or newer on the client. Local CUDA is unnecessary.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill in `.env` with your Gemini and RunPod credentials. Existing environment variables take precedence. Configure both endpoints if using both GPU tiers.

```powershell
# Generate, download, open Unity and start hand tracking.
python generate.py examples/chair.png

# Download only.
python generate.py --no-unity examples/chair.png

# 1536 cascade on the 48 GB endpoint, using the original input for comparison.
python generate.py --no-enhance-2d --no-unity --pipeline-type 1536_cascade --decimation-target 2000000 --trellis-texture-size 4096 examples/knight.png
```

Enhancement uses Gemini's image API and requires `GEMINI_API_KEY`. The original and enhanced inputs are saved beside the generated `mesh.glb` in `output/`. Use `--no-enhance-2d` to submit the original image. An enhancement failure stops generation so a run cannot silently use the wrong input. `GEMINI_IMAGE_MODEL` or `--gemini-model` selects the enhancement model.

The included [Unity viewer](UnityViewer/README.md) opens automatically after generation or resume. Install Unity Editor 6000.6.10f1 and leave `UNITY_PROJECT_PATH` blank for this project. On Windows the first launch builds a full-screen player in the background. Double-click **SpatialViewer.pyw** to reopen the latest staged model. Once Unity shows the requested GLB, the webcam bridge starts without a preview or console. Click or point at X, Y or Z to change rotation axes. Press Esc to close the viewer and release the camera. Use `--no-gestures` to skip tracking or `--no-unity` to skip both.

## RunPod deployment

[Build Spatiala RunPod image](.github/workflows/build-runpod-image.yml) tests the API/client and publishes:

```text
ghcr.io/amrnabil12/spatiala-trellis2:latest
ghcr.io/amrnabil12/spatiala-trellis2:sha-<full-commit-sha>
```

Push runtime/application changes to `main`, or run the workflow manually. See [worker setup](runpod/README.md) for the production overlay and full build.

Use the **48 GB queue for `1536_cascade` or any 4096 texture request** and the **24 GB queue for other requests**. Configure `SPATIALA_RUNPOD_ENDPOINT_ID` and `SPATIALA_RUNPOD_1536_ENDPOINT_ID` locally with `RUNPOD_API_KEY` (or route-specific keys). Attach the same persistent network volume to both endpoints. See [two-queue setup](runpod/two-queue-deployment.md). Use a SHA-tagged test image and matching `commit_id`; GitHub Actions does not reconfigure RunPod.

See [worker setup](runpod/README.md) for environment variables and API routes.

## Source map

| Path | Responsibility |
|---|---|
| `generate.py`, `generate.bat` | Image-to-3D client entry points |
| `pipeline/` | Image enhancement, endpoint routing, downloads, Unity staging |
| `trellis2/` | Microsoft's model, sampler, decoder and representation runtime |
| `o-voxel/` | Upstream sparse voxel/export code and required Eigen headers |
| `runpod/` | Worker API, Docker image, startup and deployment |
| `UnityViewer/` | Unity 6 URP stage, automatic GLB loading and gesture receiver |
| `hand_gesture_bridge.py` | MediaPipe webcam tracking and UDP view controls |
| `trellis2_mcp.py` | Optional MCP tools for remote generation and health |
| `tests/` | CPU tests with simulated provider and inference responses |
| [spatiala-pipeline.md](spatiala-pipeline.md) | Current architecture, deployment and project roadmap |

`output/`, `unity_export/`, weights, environments, private input images and secrets remain local. Three demonstration images are included. Training tooling, dataset preparation and standalone upstream demo apps are omitted from this inference-focused integration.

## Validation and provenance

```powershell
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -q
```

For a CPU-only Linux test environment, install `torch==2.7.1` from `https://download.pytorch.org/whl/cpu` before installing `requirements-test.txt`, as CI does. Tests cover serving, routing, image preparation and the upstream generation/export interface. A fingerprint check verifies all 109 retained runtime files against Microsoft revision `75fbf0183001ed9876c8dbb35de6b68552ee08bd`. The image releases finished mesh workspace buffers and the promoted LayerNorm input after their final reads; equivalence tests check geometry, normalization values and gradients. Full generation, image quality and GPU memory usage are tested on RunPod; the automated suite makes no paid API calls.

See [third-party notices](THIRD_PARTY_NOTICES.md) for exact imported revisions and licensing. TRELLIS.2 uses the included Microsoft MIT license. Model weights and external dependencies retain their own terms.
