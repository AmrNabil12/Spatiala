"""CPU-only regression checks for the opt-in 1536 low-resolution SDPA Math."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from runpod.server import low_resolution_shape_attention, _sdpa_math_varlen, _sparse_sdpa_math, _sdpa_efficient_varlen
from trellis2.modules.attention import config as dense
from trellis2.modules.sparse import config as sparse
from trellis2.modules.sparse.attention import modules as sparse_attention_modules
from trellis2.modules.sparse import VarLenTensor


class LowResolutionSDPATests(unittest.TestCase):
    def test_varlen_attention_matches_separate_math_calls(self):
        torch.manual_seed(42)
        q = torch.randn(7, 2, 8)
        k = torch.randn(9, 2, 8)
        v = torch.randn(9, 2, 4)
        with sdpa_kernel(SDPBackend.MATH):
            expected = torch.cat([
                scaled_dot_product_attention(q[:3].transpose(0, 1)[None], k[:4].transpose(0, 1)[None], v[:4].transpose(0, 1)[None])[0].transpose(0, 1),
                scaled_dot_product_attention(q[3:].transpose(0, 1)[None], k[4:].transpose(0, 1)[None], v[4:].transpose(0, 1)[None])[0].transpose(0, 1),
            ])
        self.assertTrue(torch.equal(_sdpa_math_varlen(q, k, v, [3, 4], [4, 5]), expected))

    def test_packed_self_and_cross_attention(self):
        torch.manual_seed(7)
        packed = VarLenTensor.from_tensor_list([torch.randn(3, 3, 2, 8), torch.randn(4, 3, 2, 8)])
        qkv = packed.feats
        q, k, v = qkv.unbind(1)
        with patch.object(sparse_attention_modules, "sparse_scaled_dot_product_attention", _sparse_sdpa_math):
            result = sparse_attention_modules.sparse_scaled_dot_product_attention(packed)
            self.assertTrue(torch.equal(result.feats, _sdpa_math_varlen(q, k, v, [3, 4], [3, 4])))
            query = VarLenTensor.from_tensor_list([q[:3], q[3:]])
            kv = torch.randn(2, 5, 2, 2, 8)
            keys, values = kv.reshape(10, 2, 2, 8).unbind(1)
            result = sparse_attention_modules.sparse_scaled_dot_product_attention(query, kv)
            self.assertTrue(torch.equal(result.feats, _sdpa_math_varlen(q, keys, values, [3, 4], [5, 5])))
            result = sparse_attention_modules.sparse_scaled_dot_product_attention(query, kv[:, :, 0], kv[:, :, 1])
            self.assertTrue(torch.equal(result.feats, _sdpa_math_varlen(q, keys, values, [3, 4], [5, 5])))

    def test_real_model_call_site(self):
        torch.manual_seed(17)
        x = VarLenTensor.from_tensor_list([torch.randn(3, 16), torch.randn(4, 16)])
        cond = torch.randn(2, 5, 16)
        self_attn = sparse_attention_modules.SparseMultiHeadAttention(16, 2)
        cross_attn = sparse_attention_modules.SparseMultiHeadAttention(16, 2, type="cross", qk_rms_norm=True)
        class Sampler:
            def sample(self, model):
                return self_attn(x), cross_attn(x, cond)
        low = object()
        pipeline = SimpleNamespace(shape_slat_sampler=Sampler(), models={"shape_slat_flow_model_512": low})
        original = sparse_attention_modules.sparse_scaled_dot_product_attention
        with patch.object(dense, "BACKEND", "flash_attn"), patch.object(sparse, "ATTN", "flash_attn"):
            with patch.dict(os.environ, {"SPATIALA_1536_LR_SDPA_MATH": "1", "SPATIALA_1536_HR_SDPA_MATH": "0"}):
                with low_resolution_shape_attention(pipeline, "1536_cascade"):
                    outputs = pipeline.shape_slat_sampler.sample(low)
                    for output in outputs:
                        self.assertEqual(output.feats.shape, x.feats.shape)
                        self.assertEqual(output.layout, x.layout)
                        self.assertTrue(torch.isfinite(output.feats).all())
        self.assertIs(sparse_attention_modules.sparse_scaled_dot_product_attention, original)

    def test_scope_and_restoration(self):
        low, high = object(), object()
        calls = []
        def sample(model, *args, **kwargs):
            calls.append((model, dense.BACKEND, sparse.ATTN, sparse_attention_modules.sparse_scaled_dot_product_attention is _sparse_sdpa_math))
            if kwargs.get("fail"):
                raise RuntimeError("failure")
            return model
        sampler = SimpleNamespace(sample=sample)
        pipeline = SimpleNamespace(shape_slat_sampler=sampler, models={"shape_slat_flow_model_512": low})
        with patch.object(dense, "BACKEND", "flash_attn"), patch.object(sparse, "ATTN", "flash_attn"):
            with patch.dict(os.environ, {"SPATIALA_1536_LR_SDPA_MATH": "1", "SPATIALA_1536_HR_SDPA_MATH": "0"}):
                with low_resolution_shape_attention(pipeline, "1536_cascade"):
                    self.assertIs(sampler.sample(low), low)
                    self.assertIs(sampler.sample(high), high)
                    with self.assertRaisesRegex(RuntimeError, "failure"):
                        sampler.sample(low, fail=True)
                    self.assertEqual((dense.BACKEND, sparse.ATTN), ("flash_attn", "flash_attn"))
                self.assertIs(sampler.sample, sample)
                with low_resolution_shape_attention(pipeline, "1024_cascade"):
                    sampler.sample(low)
            with patch.dict(os.environ, {"SPATIALA_1536_LR_SDPA_MATH": "0", "SPATIALA_1536_HR_SDPA_MATH": "0"}):
                with low_resolution_shape_attention(pipeline, "1536_cascade"):
                    sampler.sample(low)
        self.assertEqual(calls, [
            (low, "sdpa", "flash_attn", True), (high, "flash_attn", "flash_attn", False),
            (low, "sdpa", "flash_attn", True), (low, "flash_attn", "flash_attn", False),
            (low, "flash_attn", "flash_attn", False),
        ])

    def test_hr_chunking_full_key_value_and_sequence_boundaries(self):
        torch.manual_seed(25)
        q = torch.randn(11, 2, 8)
        k = torch.randn(13, 2, 8)
        v = torch.randn(13, 2, 4)
        expected = _sdpa_math_varlen(q, k, v, [5, 6], [6, 7])
        # 112 bytes per query row for the longer K/V sequence; force
        # multiple chunks and a non-divisible tail in both samples.
        observed = _sdpa_math_varlen(q, k, v, [5, 6], [6, 7],
                                    chunk_queries=True, score_limit=120)
        torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-6)
        with self.assertRaisesRegex(RuntimeError, "one query row"):
            _sdpa_math_varlen(q, k, v, [5, 6], [6, 7],
                             chunk_queries=True, score_limit=1)

    def test_hr_override_independent_and_restored(self):
        from functools import partial
        low, high, other = object(), object(), object()
        original_attention = sparse_attention_modules.sparse_scaled_dot_product_attention
        seen = []
        packed = VarLenTensor.from_tensor_list([torch.randn(4, 3, 2, 8)])
        def sample(model, **kwargs):
            fn = sparse_attention_modules.sparse_scaled_dot_product_attention
            seen.append((model, dense.BACKEND, fn))
            if kwargs.get("fail"):
                raise RuntimeError("test failure")
            if fn is not original_attention:
                return fn(packed)
            return model
        pipeline = SimpleNamespace(shape_slat_sampler=SimpleNamespace(sample=sample),
            models={"shape_slat_flow_model_512": low, "shape_slat_flow_model_1024": high})
        env = {"SPATIALA_1536_LR_SDPA_MATH": "1", "SPATIALA_1536_HR_SDPA_MATH": "1"}
        with patch.object(dense, "BACKEND", "flash_attn"), patch.object(sparse, "ATTN", "flash_attn"):
            with patch.dict(os.environ, env):
                with low_resolution_shape_attention(pipeline, "1536_cascade"):
                    lr = pipeline.shape_slat_sampler.sample(low)
                    hr = pipeline.shape_slat_sampler.sample(high)
                    torch.testing.assert_close(lr.feats, hr.feats)
                    self.assertIs(pipeline.shape_slat_sampler.sample(other), other)
                    with self.assertRaisesRegex(RuntimeError, "test failure"):
                        pipeline.shape_slat_sampler.sample(high, fail=True)
                    self.assertEqual(dense.BACKEND, "flash_attn")
                    self.assertIs(sparse_attention_modules.sparse_scaled_dot_product_attention, original_attention)
                self.assertIs(pipeline.shape_slat_sampler.sample, sample)
                with low_resolution_shape_attention(pipeline, "1024_cascade"):
                    self.assertIs(pipeline.shape_slat_sampler.sample(high), high)
            with patch.dict(os.environ, {**env, "SPATIALA_1536_LR_SDPA_MATH": "0"}):
                with low_resolution_shape_attention(pipeline, "1536_cascade"):
                    self.assertIs(pipeline.shape_slat_sampler.sample(low), low)
                    pipeline.shape_slat_sampler.sample(high)
        self.assertIs(seen[0][2], _sparse_sdpa_math)
        for index in (1, 3, 6):
            self.assertIsInstance(seen[index][2], partial)
            self.assertIs(seen[index][2].func, _sparse_sdpa_math)
            self.assertEqual(seen[index][2].keywords, {"chunk_queries": True})
        self.assertIs(seen[2][2], original_attention)
        self.assertIs(seen[4][2], original_attention)
        self.assertIs(seen[5][2], original_attention)

    def test_hybrid_routing_and_restoration(self):
        from functools import partial
        from runpod import server
        low, high = object(), object()
        packed = VarLenTensor.from_tensor_list([torch.randn(3, 3, 2, 8), torch.randn(4, 3, 2, 8)])
        query = VarLenTensor.from_tensor_list([torch.randn(3, 2, 8), torch.randn(4, 2, 8)])
        kv = torch.randn(2, 5, 2, 2, 8)
        original = sparse_attention_modules.sparse_scaled_dot_product_attention
        def sample(model):
            fn = sparse_attention_modules.sparse_scaled_dot_product_attention
            self.assertIsInstance(fn, partial)
            self.assertEqual(fn.keywords, {"chunk_queries": True, "efficient_self": True})
            return fn(packed), fn(query, kv)
        pipeline = SimpleNamespace(shape_slat_sampler=SimpleNamespace(sample=sample),
            models={"shape_slat_flow_model_512": low, "shape_slat_flow_model_1024": high})
        env = {"SPATIALA_1536_LR_SDPA_MATH": "0", "SPATIALA_1536_HR_SDPA_MATH": "0",
               "SPATIALA_1536_HR_SDPA_HYBRID": "1"}
        # CPU has no efficient CUDA kernel. Substitute the Math reference
        # only in this routing test; production never falls back.
        with patch.object(dense, "BACKEND", "flash_attn"), patch.object(sparse, "ATTN", "flash_attn"):
            with patch.dict(os.environ, env):
                with patch.object(server, "_sdpa_efficient_varlen", wraps=_sdpa_math_varlen) as efficient:
                    with low_resolution_shape_attention(pipeline, "1536_cascade"):
                        a, b = pipeline.shape_slat_sampler.sample(high)
                        self.assertEqual(efficient.call_count, 1)
                        self.assertTrue(torch.equal(a.feats, _sparse_sdpa_math(packed).feats))
                        self.assertTrue(torch.equal(b.feats, _sparse_sdpa_math(query, kv).feats))
                    self.assertIs(sparse_attention_modules.sparse_scaled_dot_product_attention, original)
                with patch.object(server, "_sdpa_efficient_varlen", side_effect=RuntimeError("no kernel")):
                    with low_resolution_shape_attention(pipeline, "1536_cascade"):
                        with self.assertRaisesRegex(RuntimeError, "no kernel"):
                            pipeline.shape_slat_sampler.sample(high)
                    self.assertIs(sparse_attention_modules.sparse_scaled_dot_product_attention, original)
                    self.assertEqual(dense.BACKEND, "flash_attn")
            with patch.dict(os.environ, {**env, "SPATIALA_1536_HR_SDPA_MATH": "1"}):
                with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                    with low_resolution_shape_attention(pipeline, "1536_cascade"):
                        pass

    def test_efficient_forces_backend_and_keeps_full_sequences(self):
        from contextlib import nullcontext
        q = torch.randn(7, 2, 8)
        k = torch.randn(9, 2, 8)
        v = torch.randn(9, 2, 8)
        expected = _sdpa_math_varlen(q, k, v, [3, 4], [4, 5])
        with patch("torch.nn.attention.sdpa_kernel", return_value=nullcontext()) as backend:
            with patch("torch.nn.functional.scaled_dot_product_attention",
                       wraps=scaled_dot_product_attention) as calls:
                actual = _sdpa_efficient_varlen(q, k, v, [3, 4], [4, 5])
        backend.assert_called_once_with(SDPBackend.EFFICIENT_ATTENTION)
        self.assertEqual(calls.call_count, 2)
        self.assertEqual([c.args[1].shape[-2] for c in calls.call_args_list], [4, 5])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_lr_efficient_bf16_scope_and_dtype(self):
        from runpod import server
        low, high, other = object(), object(), object()
        packed = VarLenTensor.from_tensor_list([torch.randn(3, 3, 2, 8), torch.randn(4, 3, 2, 8)])
        query = VarLenTensor.from_tensor_list([torch.randn(3, 2, 8), torch.randn(4, 2, 8)])
        kv = torch.randn(2, 5, 2, 2, 8)
        original = sparse_attention_modules.sparse_scaled_dot_product_attention
        seen = []
        def reference(q, k, v, q_lengths, kv_lengths):
            self.assertEqual((q.dtype, k.dtype, v.dtype), (torch.bfloat16,) * 3)
            seen.append((q_lengths, kv_lengths))
            return _sdpa_math_varlen(q, k, v, q_lengths, kv_lengths)
        def sample(model, fail=False):
            fn = sparse_attention_modules.sparse_scaled_dot_product_attention
            if model is not low:
                self.assertIs(fn, original)
                self.assertEqual((dense.BACKEND, sparse.ATTN), ("flash_attn", "flash_attn"))
                return model
            if fail:
                raise RuntimeError("test failure")
            return fn(packed), fn(query, kv), fn(query, kv[:, :, 0], kv[:, :, 1])
        pipeline = SimpleNamespace(shape_slat_sampler=SimpleNamespace(sample=sample),
            models={"shape_slat_flow_model_512": low, "shape_slat_flow_model_1024": high})
        env = {"SPATIALA_1536_LR_SDPA_MATH": "0", "SPATIALA_1536_LR_SDPA_EFFICIENT_BF16": "1",
               "SPATIALA_1536_HR_SDPA_MATH": "0", "SPATIALA_1536_HR_SDPA_HYBRID": "0"}
        with patch.object(dense, "BACKEND", "flash_attn"), patch.object(sparse, "ATTN", "flash_attn"):
            with patch.dict(os.environ, env):
                with patch.object(server, "_sdpa_efficient_varlen", side_effect=reference):
                    with low_resolution_shape_attention(pipeline, "1536_cascade"):
                        a, b, c = pipeline.shape_slat_sampler.sample(low)
                        self.assertEqual(a.feats.dtype, packed.feats.dtype)
                        self.assertEqual(b.feats.dtype, query.feats.dtype)
                        self.assertEqual(a.layout, packed.layout)
                        self.assertEqual(b.layout, query.layout)
                        self.assertTrue(torch.equal(b.feats, c.feats))
                        self.assertIs(pipeline.shape_slat_sampler.sample(high), high)
                        self.assertIs(pipeline.shape_slat_sampler.sample(other), other)
                        with self.assertRaisesRegex(RuntimeError, "test failure"):
                            pipeline.shape_slat_sampler.sample(low, fail=True)
                        self.assertIs(sparse_attention_modules.sparse_scaled_dot_product_attention, original)
                        self.assertEqual(dense.BACKEND, "flash_attn")
                    self.assertIs(pipeline.shape_slat_sampler.sample, sample)
                    with low_resolution_shape_attention(pipeline, "1024_cascade"):
                        self.assertIs(pipeline.shape_slat_sampler.sample(high), high)
                with patch.object(server, "_sdpa_efficient_varlen", side_effect=RuntimeError("no kernel")):
                    with low_resolution_shape_attention(pipeline, "1536_cascade"):
                        with self.assertRaisesRegex(RuntimeError, "no kernel"):
                            pipeline.shape_slat_sampler.sample(low)
                    self.assertIs(sparse_attention_modules.sparse_scaled_dot_product_attention, original)
                    self.assertEqual(dense.BACKEND, "flash_attn")
            with patch.dict(os.environ, {**env, "SPATIALA_1536_LR_SDPA_MATH": "1"}):
                with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                    with low_resolution_shape_attention(pipeline, "1536_cascade"):
                        pass
        self.assertEqual(seen, [([3, 4], [3, 4]), ([3, 4], [5, 5]), ([3, 4], [5, 5])])

    def test_large_matrix_guard(self):
        q = torch.empty(8192, 16, 1)
        with self.assertRaisesRegex(RuntimeError, "2 GiB guard"):
            _sdpa_math_varlen(q, q, q, [8192], [8192])


if __name__ == "__main__":
    unittest.main()
