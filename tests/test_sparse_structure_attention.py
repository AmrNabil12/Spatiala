import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from runpod.server import sparse_structure_attention


class SparseStructureAttentionTests(unittest.TestCase):
    def setUp(self):
        self.dense = SimpleNamespace(BACKEND="flash_attn")
        self.sparse = SimpleNamespace(ATTN="flash_attn")
        self.modules = {
            "trellis2": SimpleNamespace(),
            "trellis2.modules": SimpleNamespace(),
            "trellis2.modules.attention": SimpleNamespace(config=self.dense),
            "trellis2.modules.sparse": SimpleNamespace(config=self.sparse),
        }
        self.flags = ("flash_sdp_enabled", "math_sdp_enabled",
                      "mem_efficient_sdp_enabled", "cudnn_sdp_enabled")
        self.before = self.read_flags()
        self.noise = object()
        self.calls = []
        self.failure = False
        def native(model, noise, **kw):
            self.calls.append((self.dense.BACKEND, self.sparse.ATTN, self.read_flags(), noise, kw))
            if self.failure:
                raise RuntimeError("sampler failure")
            return noise
        self.original = native
        self.pipeline = SimpleNamespace(sparse_structure_sampler=SimpleNamespace(sample=native))

    def read_flags(self):
        return {name: getattr(torch.backends.cuda, name)()
                for name in self.flags if hasattr(torch.backends.cuda, name)}

    def test_scoped_backend_and_original_arguments(self):
        with patch.dict(sys.modules, self.modules), patch.dict(os.environ, {"SPATIALA_1536_SPARSE_SDPA": "1"}):
            rng = torch.get_rng_state().clone()
            with sparse_structure_attention(self.pipeline, "1536_cascade"):
                self.assertEqual(self.dense.BACKEND, "flash_attn")
                self.assertIs(self.pipeline.sparse_structure_sampler.sample("model", self.noise, steps=12), self.noise)
                self.assertEqual(self.dense.BACKEND, "flash_attn")
                self.assertEqual(self.read_flags(), self.before)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        dense, sparse, flags, noise, kw = self.calls[0]
        self.assertEqual((dense, sparse), ("sdpa", "flash_attn"))
        self.assertTrue(flags["math_sdp_enabled"])
        self.assertFalse(any(v for k, v in flags.items() if k != "math_sdp_enabled"))
        self.assertIs(noise, self.noise)
        self.assertEqual(kw, {"steps": 12})
        self.assertIs(self.pipeline.sparse_structure_sampler.sample, self.original)

    def test_exception_restores_all_settings(self):
        self.failure = True
        with patch.dict(sys.modules, self.modules), patch.dict(os.environ, {"SPATIALA_1536_SPARSE_SDPA": "1"}):
            with self.assertRaisesRegex(RuntimeError, "sampler failure"):
                with sparse_structure_attention(self.pipeline, "1536_cascade"):
                    self.pipeline.sparse_structure_sampler.sample("model", self.noise)
        self.assertEqual(self.dense.BACKEND, "flash_attn")
        self.assertEqual(self.read_flags(), self.before)
        self.assertIs(self.pipeline.sparse_structure_sampler.sample, self.original)

    def test_other_routes_and_diagnostic_opt_out(self):
        with patch.dict(os.environ, {"SPATIALA_1536_SPARSE_SDPA": "1"}):
            for route in ("512", "1024", "1024_cascade"):
                with sparse_structure_attention(self.pipeline, route):
                    self.assertIs(self.pipeline.sparse_structure_sampler.sample, self.original)
            with sparse_structure_attention(self.pipeline, "1536_cascade", enabled=False):
                self.assertIs(self.pipeline.sparse_structure_sampler.sample, self.original)
        with patch.dict(os.environ, {"SPATIALA_1536_SPARSE_SDPA": "0"}):
            with sparse_structure_attention(self.pipeline, "1536_cascade"):
                self.assertIs(self.pipeline.sparse_structure_sampler.sample, self.original)

    def test_invalid_configuration_rejected(self):
        with patch.dict(os.environ, {"SPATIALA_1536_SPARSE_SDPA": "invalid"}):
            with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                with sparse_structure_attention(self.pipeline, "1536_cascade"):
                    self.fail("unexpected generation")
