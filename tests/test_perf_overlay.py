import unittest
from pathlib import Path
from runpod.perf_overlay import BASE_REVISION, expected_inherited_pipeline, overlay_sources
from runpod.memory_only import patched_performance_pipeline, patched_performance_sampler

ROOT = Path(__file__).resolve().parents[1] / "trellis2/pipelines"

class OverlayTests(unittest.TestCase):
    def test_overlay_exact_contract(self):
        stock = (ROOT / "trellis2_image_to_3d.py").read_text()
        sampler = (ROOT / "samplers/flow_euler.py").read_text()
        inherited = expected_inherited_pipeline(stock)
        self.assertEqual(overlay_sources(stock, inherited, sampler, BASE_REVISION),
                         (patched_performance_pipeline(inherited), patched_performance_sampler(sampler)))
        for args in [(stock, inherited + "\n# drift", sampler, BASE_REVISION),
                     (stock, inherited, sampler, "wrong"),
                     (stock, inherited, sampler + "\n# drift", BASE_REVISION)]:
            with self.assertRaises(ValueError):
                overlay_sources(*args)
