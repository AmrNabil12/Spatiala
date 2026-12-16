import tempfile
import unittest
import numpy as np
from runpod.material_trace import MaterialTrace

class MaterialTraceTests(unittest.TestCase):
    def test_observer_preserves_result_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = MaterialTrace(tmp)
            points = np.zeros((4,3), np.float32)
            values = np.arange(24, dtype=np.float32).reshape(4,6) / 24
            original = values.copy()
            trace.initial(points, points, np.ones(4, bool), np.array([0,1,1,1], bool), values)
            trace.recovered(np.array([1]), 1)
            trace.recovered(np.array([2,3]), 2, np.array([17,19]), np.array([False,True]))
            trace.final(values)
            trace.direct(0, values[:2], np.ones(2,bool))
            trace.direct(2, values[2:], np.ones(2,bool))
            covered = np.array([[True,True,False],[True,True,False]])
            rgb = np.zeros((2,3,3),np.uint8)
            rgb[covered] = (values[:,:3]*255).astype(np.uint8)
            rest = [np.zeros((2,3,1),np.uint8) for _ in range(3)]
            sentinel = object()
            def pad(mask, *channels):
                for channel in channels:
                    channel[~mask] = channel[mask][0]
                return sentinel
            self.assertIs(trace.padding(pad, covered, rgb, *rest), sentinel)
            self.assertTrue(trace.report["complete"])
            np.testing.assert_array_equal(np.load(trace.directory/"recovery.npz")["value"], [0,1,2,3])
            np.testing.assert_array_equal(np.load(trace.directory/"donor_row.npz")["value"], [-1,-1,17,19])
            np.testing.assert_array_equal(values, original)
            self.assertTrue(trace.report["covered_base_color_unchanged"])

    def test_report_delivery(self):
        from runpod.stream_worker import collect_reports
        from pathlib import Path
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            attempt = root / "attempt"
            trace = MaterialTrace(attempt)
            paths, omitted = collect_reports(root, attempt)
            self.assertEqual(omitted, [])
            with zipfile.ZipFile(paths[-1]) as z:
                self.assertIn("material-trace/material-report.json", z.namelist())
