"""CPU verification of exact packed row ordering and final-only Euler history."""
import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from typing import *
import torch
import numpy as np
from runpod.memory_only import (packed_unique, quantized_unique, patched_performance_pipeline,
    patched_performance_sampler, SAMPLER_SIGNATURE, SAMPLER_SIGNATURE_NEW,
    SAMPLER_HISTORY, SAMPLER_HISTORY_NEW)

ROOT = Path(__file__).resolve().parents[1]
SAMPLERS = ROOT / "trellis2/pipelines/samplers"

def sampler_classes(optimized=True):
    # Load the actual class bodies without importing CUDA-dependent package initializers.
    class Edict(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__
    namespace = {**globals(), "Sampler": object, "edict": Edict,
                 "tqdm": lambda values, **kwargs: values}
    for name in ("classifier_free_guidance_mixin.py", "guidance_interval_mixin.py", "flow_euler.py"):
        source = (SAMPLERS / name).read_text()
        if optimized and name == "flow_euler.py":
            source = patched_performance_sampler(source)
        parsed = ast.parse(source)
        tree = ast.Module(body=[n for n in parsed.body if isinstance(n, ast.ClassDef)], type_ignores=[])
        exec(compile(tree, name, "exec"), namespace)
    return namespace

class GPUPerformanceTests(unittest.TestCase):
    def test_packed_unique_order_and_fallback(self):
        gen = torch.Generator().manual_seed(42)
        for dtype in (torch.int32, torch.int64):
            rows = torch.randint(-12, 13, (20000, 4), generator=gen, dtype=dtype)
            boundary = torch.tensor([[-16384, 16383, -16384, 16383],
                                     [16383, -16384, 16383, -16384]], dtype=dtype)
            rows = torch.cat([rows, rows[:500], boundary])
            for x in (rows, rows.flip(0), rows.T.contiguous().T,
                      rows[:0], torch.cat([rows, torch.full((1,4), 16384, dtype=dtype)])):
                self.assertTrue(torch.equal(packed_unique(x), x.unique(dim=0)))
                self.assertEqual(packed_unique(x).dtype, x.dtype)

    def test_audit_and_disabled(self):
        rows = torch.tensor([[0, 2, 1, 3], [0, 2, 1, 3], [0, 1, 5, 9]], dtype=torch.int32)
        for mode in ("0", "1", "audit"):
            with patch.dict(os.environ, {"SPATIALA_PACKED_COORD_UNIQUE": mode}):
                self.assertTrue(torch.equal(quantized_unique(rows), rows.unique(dim=0)))

    def test_pipeline_patch_scoped_to_generation_consumers(self):
        source = (ROOT / "trellis2/pipelines/trellis2_image_to_3d.py").read_text()
        changed = patched_performance_pipeline(source)
        self.assertEqual(changed.count("retain_history"), 5)
        self.assertEqual(changed.count("coords = quantized_unique(quant_coords)"), 1)
        with self.assertRaises(ValueError):
            patched_performance_pipeline(source.replace("quant_coords.unique(dim=0)", "other()"))

    def test_sampler_patch_reversible_and_rejects_drift(self):
        source = (SAMPLERS / "flow_euler.py").read_text()
        changed = patched_performance_sampler(source)
        restored = changed.replace(SAMPLER_SIGNATURE_NEW, SAMPLER_SIGNATURE, 1)
        restored = restored.replace(SAMPLER_HISTORY_NEW, SAMPLER_HISTORY, 1)
        self.assertEqual(restored, source)
        with self.assertRaises(ValueError):
            patched_performance_sampler(source + "\n# drift")

    def test_final_only_preserves_euler_and_cfg(self):
        classes = sampler_classes()
        stock_classes = sampler_classes(optimized=False)
        for name in ("FlowEulerSampler", "FlowEulerCfgSampler", "FlowEulerGuidanceIntervalSampler"):
            sampler = classes[name](sigma_min=.001)
            x = torch.randn(1, 8, 4, generator=torch.Generator().manual_seed(42))
            positive, negative = torch.ones_like(x), torch.zeros_like(x)
            kwargs = {"cond": positive, "steps": 12, "rescale_t": 1.5, "verbose": False}
            if name != "FlowEulerSampler":
                kwargs.update(neg_cond=negative, guidance_strength=3.0, guidance_rescale=.3)
            if name == "FlowEulerGuidanceIntervalSampler":
                kwargs["guidance_interval"] = (.2, .8)
            calls = []
            def model(x, t, cond, **kwargs):
                calls.append(t.clone())
                return x * .2 + cond * .1 + t.reshape(-1,1,1) * .0001
            baseline = stock_classes[name](sigma_min=.001).sample(model, x.clone(), **kwargs)
            baseline_calls = calls[:]
            calls.clear()
            retained = sampler.sample(model, x.clone(), **kwargs)
            self.assertTrue(torch.equal(retained.samples, baseline.samples))
            self.assertEqual(len(retained.pred_x_t), 12)
            self.assertEqual(len(retained.pred_x_0), 12)
            calls.clear()
            final = sampler.sample(model, x.clone(), retain_history=False, **kwargs)
            self.assertTrue(torch.equal(final.samples, baseline.samples))
            self.assertEqual(len(baseline.pred_x_t), 12)
            self.assertEqual(len(baseline.pred_x_0), 12)
            self.assertEqual(final.pred_x_t, [])
            self.assertEqual(final.pred_x_0, [])
            self.assertEqual(len(calls), len(baseline_calls))
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(calls, baseline_calls)))

if __name__ == "__main__":
    unittest.main()
