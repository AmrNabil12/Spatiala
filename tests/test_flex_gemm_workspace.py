import os
import importlib.util
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import torch

from runpod.flex_gemm_workspace import (
    HEADER, HEADER_NEW, ANCHOR, REPLACEMENT, patched_source, apply)


class FlexGemmWorkspaceTests(unittest.TestCase):
    def test_patch_only_adds_lifetime_releases(self):
        source = HEADER + "// source\n" + ANCHOR + "// gather\n"
        actual = patched_source(source)
        self.assertEqual(actual.replace(HEADER_NEW, HEADER, 1)
                         .replace(REPLACEMENT, ANCHOR, 1), source)
        self.assertIn("binary_code = torch::Tensor();", actual)
        self.assertIn("neigh_mask_T = torch::Tensor();", actual)
        with self.assertRaises(ValueError):
            patched_source(source + ANCHOR)
        with self.assertRaises(ValueError):
            patched_source(source.replace(ANCHOR, ""))

    def test_git_blob_hash_and_generated_cpp_escape(self):
        import hashlib
        from runpod import flex_gemm_workspace as workspace
        source = HEADER + ANCHOR
        raw = source.encode()
        sha = hashlib.sha1(b"blob " + str(len(raw)).encode() + bytes([0]) + raw).hexdigest()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "native.cu"
            path.write_bytes(raw)
            with patch.object(workspace, "SOURCE_BLOB", sha):
                apply(path)
            self.assertEqual(path.read_text(), patched_source(source))
            self.assertIn("memory_only[1] == '" + chr(92) + "0'", path.read_text())
            self.assertNotIn(chr(0), path.read_text())

    def test_unknown_native_source_is_never_written(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "native.cu"
            original = HEADER + ANCHOR
            path.write_text(original)
            with self.assertRaises(ValueError):
                apply(path)
            self.assertEqual(path.read_text(), original)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('flex_gemm'),
                         "native CUDA and FlexGEMM qualification")
    def test_native_five_outputs_exact(self):
        from flex_gemm import kernels
        # Same input, same installed native function, different storage lifetime.
        # Default stream is used; no startup canary or change to generation.
        n = 1024
        rng = torch.Generator().manual_seed(42)
        table = torch.randint(n, (n, 27), generator=rng, dtype=torch.int64)
        table[torch.rand(n, 27, generator=rng) < .35] = 2**32 - 1
        table = table.to(dtype=torch.uint32, device="cuda")
        fn = kernels.cuda.neighbor_map_post_process_for_masked_implicit_gemm_1
        with torch.cuda.stream(torch.cuda.default_stream()):
            with patch.dict(os.environ, {"SPATIALA_MEMORY_ONLY": "0"}):
                expected = fn(table)
            with patch.dict(os.environ, {"SPATIALA_MEMORY_ONLY": "1"}):
                actual = fn(table)
            torch.cuda.synchronize()
        self.assertEqual(len(expected), 5)
        for a, b in zip(expected, actual):
            self.assertEqual(a.dtype, b.dtype)
            self.assertEqual(a.shape, b.shape)
            self.assertTrue(torch.equal(a.contiguous().view(torch.uint8),
                                        b.contiguous().view(torch.uint8)))
