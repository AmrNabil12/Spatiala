"""Read-only material bake provenance. Diagnostic data never feeds the exporter."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

def host(x):
    return x.detach().cpu().numpy().copy() if hasattr(x, "detach") else np.array(x, copy=True)

class MaterialTrace:
    def __init__(self, directory):
        self.directory = Path(directory) / "material-trace"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.data = {}
        self.report = {"complete": False, "direct_reference": "existing _retry_surface, diagnostic only; unsupported values are not meaningful",
                       "coverage_order": "row-major covered texels, before GLB UV convention conversion",
                       "recovery_codes": {"0": "native interpolation", "1": "surface retry", "2": "local nearest", "3": "global nearest"}}
        self.flush()

    def flush(self):
        (self.directory / "material-report.json").write_text(json.dumps(self.report, indent=2))

    def initial(self, projected, surface, finite, missing, values):
        if self.data:
            raise ValueError("Expected exactly one material bake")
        n = len(values)
        if n > 2048**2 or values.shape[1] > 16:
            raise ValueError("Material diagnostic exceeds bounded 2048 texture / 16 channel limit")
        self.data.update(projected=host(projected), surface=host(surface), valid_projection=host(finite),
                         missing=host(missing), native=host(values))
        self.data["recovery"] = np.zeros(n, np.uint8)
        self.data["donor_row"] = np.full(n, -1, np.int64)
        self.data["direct"] = np.empty((n, values.shape[1]), np.float32)
        self.data["direct_supported"] = np.zeros(n, bool)
        self.direct_end = 0

    def recovered(self, rows, code, donors=None, far=None):
        rows = host(rows).astype(np.int64)
        self.data["recovery"][rows] = code
        if donors is not None:
            self.data["donor_row"][rows] = host(donors)
        if far is not None:
            self.data["recovery"][rows[host(far).astype(bool)]] = 3

    def final(self, values):
        self.data["final"] = host(values)

    def direct(self, start, values, supported):
        if start != self.direct_end:
            raise ValueError("Noncontiguous direct material evidence")
        end = start + len(values)
        self.data["direct"][start:end] = host(values)
        self.data["direct_supported"][start:end] = host(supported)
        self.direct_end = end

    def padding(self, original, covered, *channels):
        if len(channels) != 4 or len(self.data.get("final", [])) != int(covered.sum()):
            raise ValueError("Coverage and material rows disagree")
        if self.direct_end != int(covered.sum()):
            raise ValueError("Incomplete direct material reference")
        mask = np.array(covered, dtype=bool, copy=True)
        before = np.array(channels[0], copy=True)
        result = original(covered, *channels)
        after = np.array(channels[0], copy=True)
        if not np.array_equal(before[mask], after[mask]):
            raise ValueError("Padding changed covered base color")
        self.data["covered"] = mask
        self.data["base_before_padding"] = before
        self.data["base_after_padding"] = after
        self.data["metallic_after_padding"] = np.array(channels[1], copy=True)
        self.data["roughness_after_padding"] = np.array(channels[2], copy=True)
        self.data["alpha_after_padding"] = np.array(channels[3], copy=True)
        # Split arrays into individual files so the bounded delivery code can
        # detect omitted evidence, without creating a single giant archive member.
        for name, value in self.data.items():
            np.savez_compressed(self.directory / (name + ".npz"), value=value)
        self.report.update(covered=int(mask.sum()), texture_shape=list(mask.shape),
                           recovered_counts=np.bincount(self.data["recovery"], minlength=4).tolist(),
                           invalid_projection=int((~self.data["valid_projection"]).sum()),
                           missing=int(self.data["missing"].sum()), direct_supported=int(self.data["direct_supported"].sum()),
                           covered_base_color_unchanged=True,
                           arrays=sorted(self.data), complete=True)
        self.flush()
        self.data.clear()
        return result

@contextmanager
def material_trace(directory, params):
    if os.getenv("SPATIALA_MATERIAL_TRACE", "0") != "1":
        yield
        return
    if params.pipeline_type != "1536_cascade" or params.texture_size != 2048 or os.getenv("SPATIALA_VANILLA_EXPORT", "0") == "1":
        raise ValueError("Material trace requires 1536_cascade, 2048 texture, material recovery exporter")
    # Exporter imports material_support by its flat runtime name.
    import material_support
    import o_voxel.postprocess as exporter
    trace = MaterialTrace(directory)
    trace.report["params"] = params.model_dump()
    trace.report["revision"] = os.getenv("SPATIALA_REVISION")
    original = exporter.extend_uv_padding
    def observed(covered, *channels):
        return trace.padding(original, covered, *channels)
    try:
        with patch.object(material_support, "_DIAGNOSTIC", trace), patch.object(exporter, "extend_uv_padding", observed):
            yield
    finally:
        trace.flush()
