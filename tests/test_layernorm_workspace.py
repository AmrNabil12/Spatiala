"""Test the Docker overlay against the pinned normalization code on the same inputs."""
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
import weakref
from unittest.mock import patch

import torch
from trellis2.modules import norm as stock


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("trellis2/modules/norm.py")
OVERLAY = ROOT / "runpod/layernorm-workspace.patch"


def tensor_bytes(tensor):
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


class LayerNormWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / SOURCE
            path.parent.mkdir(parents=True)
            # Match Linux image source when this test runs on a Windows checkout.
            path.write_bytes((ROOT / SOURCE).read_bytes().replace(b"\r\n", b"\n"))
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(OVERLAY)],
                           cwd=directory, check=True)
            expected = "299e8a5cf825e02a861f024e3959733709c1d41f71737c9d92dd135798cc3097"
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise AssertionError("Installed LayerNorm source differs from the verified overlay")
            spec = importlib.util.spec_from_file_location("trellis2.modules.overlay_norm", path)
            cls.overlay = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.overlay)

    def test_cast_lifetime_and_values(self):
        # Keep byte copies and a weak reference only. Holding tensor arguments in a mock
        # would extend their lifetime at exactly the point this regression tests.
        values = torch.randn(4097, 64, generator=torch.Generator().manual_seed(42)).half()

        def run(module):
            cast = module.manual_cast
            intermediate = None
            live = []
            values_at_casts = []

            def inspect_cast(tensor, dtype):
                nonlocal intermediate
                if dtype == values.dtype:
                    live.append(intermediate() is not None)
                    values_at_casts.append(hashlib.sha256(tensor_bytes(tensor)).digest())
                result = cast(tensor, dtype)
                values_at_casts.append(hashlib.sha256(tensor_bytes(result)).digest())
                if dtype == torch.float32:
                    intermediate = weakref.ref(result)
                return result

            layer = module.LayerNorm32(64, eps=1e-6, elementwise_affine=False)
            with torch.no_grad(), patch.object(module, "manual_cast", inspect_cast):
                result = layer(values)
            return values_at_casts, tensor_bytes(result), live

        baseline, candidate = run(stock), run(self.overlay)
        self.assertEqual(baseline[:2], candidate[:2])
        self.assertEqual(baseline[2], [True])
        self.assertEqual(candidate[2], [False])

    def test_outputs_and_backward(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for affine in (False, True):
                with self.subTest(dtype=dtype, affine=affine):
                    values = torch.randn(129, 64, generator=torch.Generator().manual_seed(73)).to(dtype)
                    results = []
                    for module in (stock, self.overlay):
                        layer = module.LayerNorm32(64, eps=1e-6, elementwise_affine=affine)
                        x = values.detach().requires_grad_()
                        output = layer(x)
                        output.float().square().sum().backward()
                        results.append([tensor_bytes(v) for v in
                                        (output, x.grad, *(p.grad for p in layer.parameters()))])
                    self.assertEqual(*results)
