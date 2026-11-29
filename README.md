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
# Enhance the image, generate on the 24 GB endpoint, download without Unity.
python generate.py --no-unity examples/chair.png

# 1536 cascade on the 96 GB endpoint, using the original input for comparison.
python generate.py --no-enhance-2d --no-unity --pipeline-type 1536_cascade --decimation-target 2000000 --trellis-texture-size 4096 examples/knight.png
```

Enhancement uses Gemini's image API and requires `GEMINI_API_KEY`. The original and enhanced inputs are saved beside the generated `mesh.glb` in `output/`. Use `--no-enhance-2d` to submit the original image. An enhancement failure stops generation so a run cannot silently use the wrong input. `GEMINI_IMAGE_MODEL` or `--gemini-model` selects the enhancement model.

For viewing, set `UNITY_PROJECT_PATH` to your existing SpatialViewer Unity project and omit `--no-unity`. That project must implement the GLB watch-folder and UDP interfaces described in [the pipeline guide](spatiala-pipeline.md); the external Unity Editor project is not included here. `--no-gestures` disables webcam control. `--no-preview` hides the webcam preview.

## RunPod deployment

[Build Spatiala RunPod image](.github/workflows/build-runpod-image.yml) tests the API/client and publishes:

```text
ghcr.io/amrnabil12/spatiala-trellis2:latest
ghcr.io/amrnabil12/spatiala-trellis2:sha-<full-commit-sha>
```

Push runtime/application changes to `main`, or run the workflow manually. Build locally from the repository root with `docker build -f runpod/Dockerfile -t spatiala-trellis2 .`.

Use a **96 GB GPU for `1536_cascade`** and a separate **24 GB GPU for other pipelines**. Set `HF_TOKEN` and worker `API_KEY` through RunPod, and attach persistent storage for weights and results. The image includes CUDA 12.8 and Blackwell support. For future builds, keep Container Image on `:latest`, then update `commit_id` to the newly published short hash (7+ characters) or full SHA and save/redeploy. Startup checks the prefix against the pulled image's full revision before loading weights. Use an explicit immutable SHA image tag to select an older artifact. The workflow does not deploy or reconfigure RunPod.

See [worker setup](runpod/README.md) for environment variables and API routes.

## Source map

| Path | Responsibility |
|---|---|
| `generate.py`, `generate.bat` | Image-to-3D client entry points |
| `pipeline/` | Image enhancement, endpoint routing, downloads, Unity staging |
| `trellis2/` | Microsoft's model, sampler, decoder and representation runtime |
| `o-voxel/` | Upstream sparse voxel/export code and required Eigen headers |
| `runpod/` | Worker API, Docker image, material sampling fixes, startup |
| `hand_gesture_bridge.py` | MediaPipe webcam tracking and UDP view controls |
| `trellis2_mcp.py` | Optional MCP tools for remote generation and health |
| `tests/` | CPU tests with simulated provider and inference responses |
| [spatiala-pipeline.md](spatiala-pipeline.md) | Current architecture, deployment and project roadmap |

`output/`, `unity_export/`, weights, environments, private input images and secrets remain local. Three demonstration images are included. Training tooling, dataset preparation and standalone upstream demo apps are omitted from this inference-focused integration.

## Validation and provenance

```powershell
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -q
git apply --check runpod/material-sampling.patch
```

For a CPU-only Linux test environment, install `torch==2.7.1` from `https://download.pytorch.org/whl/cpu` before installing `requirements-test.txt`, as CI does. The suite tests safe LayerNorm batching (including the observed 69.7-million-row decoder shape through metadata), the reusable sparse material sampler against an independent eight-neighbor reference, decoded-surface voxel correspondence, and the patched exporter's validity gate. CUDA tests check normalization equality and dtype preservation when a local GPU is available. Full TRELLIS/renderer integration, real image quality and production GPU memory usage must still be checked on RunPod. The tests make no paid API calls. The upstream cascade can reduce internal resolution when its token budget is exceeded; a pipeline name alone does not guarantee decoded resolution.

See [third-party notices](THIRD_PARTY_NOTICES.md) for exact imported revisions and licensing. TRELLIS.2 uses the included Microsoft MIT license. Model weights and external dependencies retain their own terms.
