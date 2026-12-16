import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from runpod.stage_geometry import StageTrace, roi_mask, instrument
from runpod.geometry_depth import CAMERA, projection

class FakeRaster:
    def raster(self, vertices, nv, faces, nf, matrix, depth, width, height):
        depth[0, 0] = 3.0
        return 0

class StageGeometryTests(unittest.TestCase):
    def test_exact_roi_and_cap(self):
        matrix = projection("glb")
        x, y = CAMERA["roi_center"]
        center = np.linalg.solve(matrix[:, :3], np.array([x, y, 3.5])-matrix[:,3])
        v = np.array([center, center+[.0001,0,0], center+[0,.0001,0]], dtype=np.float32)
        f = np.array([[0,1,2]], np.int32)
        self.assertTrue(roi_mask(v[f], matrix)[0])
        with tempfile.TemporaryDirectory() as tmp:
            trace = StageTrace(tmp, FakeRaster())
            trace.capture("9.to_glb", (v,f))
            with np.load(trace.directory / "08_final_glb-roi-mesh.npz") as data:
                np.testing.assert_array_equal(data["triangles"], v[f])
                np.testing.assert_array_equal(data["original_vertex_indices"], f)
                np.testing.assert_array_equal(data["original_face_indices"], [0])
            report = json.loads((trace.directory / "stage-report.json").read_text())
            self.assertFalse(report["complete"])
            self.assertEqual(report["stages"]["08_final_glb"]["roi_mesh_status"], "captured")
        with tempfile.TemporaryDirectory() as tmp, patch("runpod.stage_geometry.ROI_CAP", 0):
            trace = StageTrace(tmp, FakeRaster())
            trace.capture("9.to_glb", (v,f))
            self.assertEqual(trace.report["stages"]["08_final_glb"]["roi_mesh_status"], "cap_exceeded")
            self.assertFalse((trace.directory / "08_final_glb-roi-mesh.npz").exists())

    def test_instrument_returns_same_objects_and_restores(self):
        from unittest.mock import Mock
        value = object()
        fdg = SimpleNamespace(flexible_dual_grid_to_mesh=lambda: value)
        remesh = SimpleNamespace(remesh_narrow_band_dc=lambda *a: value)
        exporter = SimpleNamespace(to_glb=lambda: value)
        class Mesh:
            def fill_holes(self): return value
            def simplify(self): return value
        class Cu:
            def uv_unwrap(self): return (value, value)
        original = fdg.flexible_dual_grid_to_mesh
        trace = Mock()
        with instrument(trace, fdg, Mesh, Cu, remesh, [exporter], None):
            self.assertIs(fdg.flexible_dual_grid_to_mesh(), value)
            self.assertIs(Mesh().fill_holes(), value)
            self.assertIs(Mesh().simplify(), value)
            self.assertIs(remesh.remesh_narrow_band_dc(value,value), value)
            self.assertIs(exporter.to_glb(), value)
        self.assertIs(fdg.flexible_dual_grid_to_mesh, original)
        self.assertEqual(trace.capture.call_count, 6)

    def test_report_delivery(self):
        from runpod.stream_worker import collect_reports
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            attempt = root / "attempt"
            geometry = attempt / "geometry-depth"
            geometry.mkdir(parents=True)
            (geometry / "stage-report.json").write_text("{}")
            (geometry / "01_raw_dual_grid-roi-mesh.npz").write_bytes(b"evidence")
            paths, omitted = collect_reports(root, attempt)
            self.assertEqual(omitted, [])
            with zipfile.ZipFile(paths[-1]) as archive:
                self.assertIn("geometry-depth/01_raw_dual_grid-roi-mesh.npz", archive.namelist())
