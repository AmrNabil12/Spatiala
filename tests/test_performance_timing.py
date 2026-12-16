"""CPU checks for the opt-in timing probe; no GPU or network required."""
import os
import sys
import types
import unittest
from unittest.mock import patch

from runpod.queue_handler import PerformanceTiming


class PerformanceTimingTests(unittest.TestCase):
    def test_disabled_is_inert(self):
        with patch.dict(os.environ, {"SPATIALA_PERF_TIMING": "0"}):
            timer = PerformanceTiming()
        with timer.span("operation"), timer.observe_export():
            timer.mark("stage")
        self.assertEqual(timer.calls, {})
        self.assertEqual(timer.marks, [])

    def test_nested_methods_preserve_result_and_restore(self):
        class Atlas:
            def add_mesh(self, value):
                return value

        class CuMesh:
            def uv_unwrap(self, value):
                return Atlas().add_mesh(value)

        cumesh = types.ModuleType("cumesh")
        xatlas = types.ModuleType("cumesh.xatlas")
        cumesh.CuMesh = CuMesh
        xatlas.Atlas = Atlas
        original = CuMesh.uv_unwrap
        sentinel = object()
        with patch.dict(os.environ, {"SPATIALA_PERF_TIMING": "1"}):
            timer = PerformanceTiming()
        with patch.dict(sys.modules, {"cumesh": cumesh, "cumesh.xatlas": xatlas}):
            with timer.observe_export():
                self.assertIs(CuMesh().uv_unwrap(sentinel), sentinel)
            self.assertIs(CuMesh.uv_unwrap, original)
        self.assertEqual(timer.calls["CuMesh.uv_unwrap"]["calls"], 1)
        self.assertEqual(timer.calls["Atlas.add_mesh"]["calls"], 1)

    def test_exception_propagates_and_timing_recorded(self):
        with patch.dict(os.environ, {"SPATIALA_PERF_TIMING": "1"}):
            timer = PerformanceTiming()
        with self.assertRaisesRegex(ValueError, "failure"):
            with timer.span("operation"):
                raise ValueError("failure")
        self.assertEqual(timer.calls["operation"]["calls"], 1)


if __name__ == "__main__":
    unittest.main()
