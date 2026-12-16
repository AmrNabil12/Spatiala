"""CPU regression tests for conditioning transfer reuse."""
import os
import unittest
from unittest.mock import patch
from runpod.server import reuse_conditioning_residency


class Model:
    def __init__(self):
        self.moves = []
    def to(self, device):
        self.moves.append(device)
    def cpu(self):
        self.moves.append("cpu")


class Pipeline:
    def __init__(self):
        self.low_vram = True
        self.device = "cuda"
        self.image_cond_model = Model()
        self.encodes = []
    def get_cond(self, image, resolution, include_neg_cond=True):
        if self.low_vram:
            self.image_cond_model.to(self.device)
        self.encodes.append((image, resolution, include_neg_cond))
        if image == "fail":
            raise RuntimeError("encode failed")
        output = (image, resolution, include_neg_cond)
        if self.low_vram:
            self.image_cond_model.cpu()
        return output


class ConditioningResidencyTests(unittest.TestCase):
    def test_reuse_preserves_encoding_and_offloads_before_next_stage(self):
        baseline, optimized = Pipeline(), Pipeline()
        expected = [baseline.get_cond("image", r) for r in (512, 1024)]
        original = optimized.get_cond
        with patch.dict(os.environ, {"SPATIALA_REUSE_COND_RESIDENCY": "1"}):
            with reuse_conditioning_residency(optimized, "1536_cascade"):
                actual = [optimized.get_cond("image", r) for r in (512, 1024)]
                self.assertTrue(optimized.low_vram)
                self.assertEqual(optimized.image_cond_model.moves, ["cuda", "cpu"])
        self.assertEqual(optimized.get_cond, original)
        self.assertEqual(expected, actual)
        self.assertEqual(baseline.encodes, optimized.encodes)
        self.assertEqual(baseline.image_cond_model.moves, ["cuda", "cpu", "cuda", "cpu"])

    def test_scope_and_exception_cleanup(self):
        for flag, pipeline_type in (("0", "1536_cascade"), ("1", "1024_cascade")):
            p = Pipeline()
            with patch.dict(os.environ, {"SPATIALA_REUSE_COND_RESIDENCY": flag}):
                with reuse_conditioning_residency(p, pipeline_type):
                    p.get_cond("image", 512)
                    p.get_cond("image", 1024)
            self.assertEqual(p.image_cond_model.moves, ["cuda", "cpu", "cuda", "cpu"])
        p = Pipeline()
        original = p.get_cond
        with patch.dict(os.environ, {"SPATIALA_REUSE_COND_RESIDENCY": "1"}):
            with self.assertRaisesRegex(RuntimeError, "encode failed"):
                with reuse_conditioning_residency(p, "1536_cascade"):
                    p.get_cond("image", 512)
                    p.get_cond("fail", 1024)
        self.assertEqual(p.get_cond, original)
        self.assertTrue(p.low_vram)
        self.assertEqual(p.image_cond_model.moves, ["cuda", "cpu"])


if __name__ == "__main__":
    unittest.main()
