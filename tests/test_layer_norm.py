"""Test the real normalization source without importing native CUDA packages."""
import ast
import types
import unittest
from pathlib import Path
from typing import List, Optional
from unittest.mock import patch

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]


def load_norm():
    # Importing trellis2 initializes CuMesh/FlexGEMM. Execute this small pure
    # torch module and its real manual_cast helper without package side effects.
    utilities = ast.parse((ROOT / 'trellis2/modules/utils.py').read_text(encoding='utf-8'))
    cast = next(node for node in utilities.body if isinstance(node, ast.FunctionDef) and node.name == 'manual_cast')
    source = ast.parse((ROOT / 'trellis2/modules/norm.py').read_text(encoding='utf-8'))
    source.body = [cast] + [node for node in source.body
                           if not isinstance(node, ast.ImportFrom) or not node.level]
    module = types.ModuleType('norm_under_test')
    module.torch = torch
    exec(compile(source, 'trellis2/modules/norm.py', 'exec'), module.__dict__)
    return module


norm = load_norm()


class LayerNormTests(unittest.TestCase):
    def test_small_inputs_keep_the_original_single_call(self):
        x = torch.randn(19, 64)
        reference = F.layer_norm(x, (64,))
        with patch.object(norm.F, 'layer_norm', wraps=F.layer_norm) as operation:
            actual = norm.layer_norm(x, (64,))
        operation.assert_called_once()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_batches_preserve_affine_parameters_epsilon_and_all_rows(self):
        x, weight, bias = torch.randn(29, 8), torch.randn(8), torch.randn(8)
        reference = F.layer_norm(x, (8,), weight, bias, 1e-6)
        with patch.object(norm, '_LAYER_NORM_MAX_ELEMENTS', 63):
            actual = norm.layer_norm(x, (8,), weight, bias, 1e-6)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_real_1536_shape_is_split_without_allocating_gpu_memory(self):
        x = torch.empty(69_716_605, 64, device='meta')
        calls = []

        def operation(chunk, *args):
            calls.append((chunk.shape[0], chunk.numel(), chunk.storage_offset()))
            return torch.empty_like(chunk)

        with patch.object(norm.F, 'layer_norm', side_effect=operation):
            actual = norm.layer_norm(x, (64,))
        self.assertEqual(actual.shape, x.shape)
        self.assertEqual(sum(rows for rows, _, _ in calls), len(x))
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(elements <= (1 << 31) - 1 for _, elements, _ in calls))
        offset = 0
        for _, elements, actual_offset in calls:
            self.assertEqual(actual_offset, offset)
            offset += elements
        # The old kernel's unsigned blockIdx.x * width wraps at this row.
        self.assertEqual(((1 << 26) * 64) % (1 << 32), 0)
        self.assertGreater(x.numel(), 1 << 32)

    def test_noncontiguous_inputs_and_multiple_normalized_dimensions(self):
        x = torch.randn(4, 3, 8).transpose(0, 1)
        reference = F.layer_norm(x, (4, 8))
        with patch.object(norm, '_LAYER_NORM_MAX_ELEMENTS', 63):
            actual = norm.layer_norm(x, (4, 8))
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_gradients_are_preserved(self):
        x, weight, bias = torch.randn(21, 8, requires_grad=True), torch.randn(8, requires_grad=True), torch.randn(8, requires_grad=True)
        reference = torch.autograd.grad(F.layer_norm(x, (8,), weight, bias).square().sum(), (x, weight, bias))
        with patch.object(norm, '_LAYER_NORM_MAX_ELEMENTS', 63):
            actual = torch.autograd.grad(norm.layer_norm(x, (8,), weight, bias).square().sum(), (x, weight, bias))
        for got, expected in zip(actual, reference):
            torch.testing.assert_close(got, expected)

    def test_layer_norm32_keeps_the_existing_fp32_cast_and_output_dtype(self):
        model = norm.LayerNorm32(8, eps=1e-6)
        x = torch.randn(27, 8, dtype=torch.float16)
        expected = F.layer_norm(x.float(), (8,), model.weight, model.bias, model.eps).half()
        with patch.object(norm, '_LAYER_NORM_MAX_ELEMENTS', 63):
            actual = model(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_decoder_forward_uses_safe_normalization_before_the_original_output_layer(self):
        source = ast.parse((ROOT / 'trellis2/models/sc_vaes/sparse_unet_vae.py').read_text(encoding='utf-8'))
        decoder = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == 'SparseUnetVaeDecoder')
        forward = next(node for node in decoder.body if isinstance(node, ast.FunctionDef) and node.name == 'forward')

        class Sparse:
            def __init__(self, features):
                self.feats, self.dtype = features, features.dtype

            def type(self, dtype):
                return Sparse(self.feats.type(dtype))

            def replace(self, features):
                return Sparse(features)

        namespace = dict(torch=torch, sp=types.SimpleNamespace(SparseTensor=Sparse), Optional=Optional,
                         List=List, F=F, layer_norm=norm.layer_norm)
        exec(compile(ast.Module(body=[forward], type_ignores=[]), 'decoder-forward', 'exec'), namespace)
        output = torch.nn.Linear(64, 6)
        model = types.SimpleNamespace(from_latent=lambda x: x, dtype=torch.float32, blocks=[],
                                      pred_subdiv=False, training=False,
                                      output_layer=lambda x: x.replace(output(x.feats)))
        x = torch.randn(21, 64)
        expected = output(F.layer_norm(x, (64,)))
        with patch.object(norm, '_LAYER_NORM_MAX_ELEMENTS', 127):
            actual = namespace['forward'](model, Sparse(x))
        torch.testing.assert_close(actual.feats, expected, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA tensor path requires a local GPU')
    def test_cuda_batches_are_bitwise_equal_to_the_original_per_row_math(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn(529, 64, device='cuda', dtype=dtype)
                weight, bias = torch.randn(64, device='cuda', dtype=dtype), torch.randn(64, device='cuda', dtype=dtype)
                expected = F.layer_norm(x, (64,), weight, bias, 1e-6)
                with patch.object(norm, '_LAYER_NORM_MAX_ELEMENTS', 127 * 64):
                    actual = norm.layer_norm(x, (64,), weight, bias, 1e-6)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA autocast requires a local GPU')
    def test_cuda_autocast_keeps_the_original_result_dtype(self):
        x = torch.randn(27, 64, device='cuda', dtype=torch.float16)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            expected = F.layer_norm(x, (64,))
            with patch.object(norm, '_LAYER_NORM_MAX_ELEMENTS', 127):
                actual = norm.layer_norm(x, (64,))
        self.assertEqual(actual.dtype, expected.dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
