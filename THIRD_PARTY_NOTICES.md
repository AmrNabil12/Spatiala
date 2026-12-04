# Third-party source and provenance

Spatiala integrates inference/runtime source from [AmrNabil12/TRELLIS.2](https://github.com/AmrNabil12/TRELLIS.2) at commit `2e2090549ea6adc009dd35e3a51b949dfc2181d3`.

- `trellis2/` contains the model/runtime modules, pipelines, renderers, representations and utilities. Training and dataset packages are omitted.
- `o-voxel/o_voxel/`, `o-voxel/src/`, `o-voxel/setup.py` and `o-voxel/pyproject.toml` contain the upstream voxel runtime and extension build source. Standalone examples/assets are omitted.
- The runtime derives from [Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2), revision `75fbf0183001ed9876c8dbb35de6b68552ee08bd`. The Microsoft MIT license is retained in [LICENSE](LICENSE). Existing notices in individual files remain intact.
- `o-voxel/third_party/eigen/Eigen/` vendors the headers required by o-voxel from [Eigen](https://gitlab.com/libeigen/eigen), revision `21e4582d1739107337a03460c81412981130373e`. Eigen's `COPYING*` notices are included beside the headers. Eigen is primarily MPL-2.0; the included files retain their individual notices. No Eigen Git submodule or training/demo data is required to build this checkout.

Spatiala's serving/application code is maintained in `pipeline/`, `runpod/` and the root entry points. The 109 retained model/voxel runtime files match Microsoft revision `75fbf0183001ed9876c8dbb35de6b68552ee08bd` after newline normalization. CI verifies these files against the Git blob hashes recorded in `tests/upstream_runtime_hashes.json`. During image construction, source-hash-checked overlays release finished neighbor-coordinate buffers before inference triangle construction, release the promoted FP32 LayerNorm input before its output cast, and return unused PyTorch cache to the CUDA driver before native hole filling in low-VRAM mode. These change workspace lifetime in the installed copies without changing geometry or normalization calculations; see `runpod/OOM-investigation.md`. A separate exporter overlay replaces Telea UV padding with shared-donor extension from covered surface samples, preserving baked texels. Native CuMesh code is unchanged.

The Docker image also installs external projects such as PyTorch, nvdiffrast, CuMesh, FlexGEMM, FlashAttention and utils3d. These dependencies retain their own licenses. Their source URLs and any pinned versions appear in `runpod/Dockerfile`. Pretrained model weights are downloaded separately and retain their model-specific terms.

This repository's public history starts with the Spatiala integration. Legacy repository history, downloaded weights, generated models, local environments, private reference images and credentials are not imported into it.
