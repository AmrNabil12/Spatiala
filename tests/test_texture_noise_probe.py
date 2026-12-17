import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from runpod.texture_noise_probe import replacement_noise, texture_noise_probe

class Sparse:
    def __init__(self, feats, coords):
        self.feats, self.coords = feats, coords
    def replace(self, feats):
        return Sparse(feats, self.coords)

class TextureNoiseTests(unittest.TestCase):
    def test_private_rng_and_coordinates(self):
        noise = Sparse(torch.zeros(4, 3), torch.arange(16).reshape(4,4))
        state = torch.random.get_rng_state().clone()
        a = replacement_noise(noise, 43)
        b = replacement_noise(noise, 43)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(a.feats,b.feats))
        self.assertIs(a.coords, noise.coords)
        self.assertTrue(torch.equal(noise.feats, torch.zeros(4,3)))
        self.assertFalse(torch.equal(a.feats, replacement_noise(noise,44).feats))

    def test_probe_only_replaces_noise(self):
        n = Sparse(torch.ones(4,3), torch.arange(16).reshape(4,4))
        shape = Sparse(torch.zeros(4,2),n.coords)
        received = []
        def sample(model, noise, **kwargs):
            received.append((model,noise,kwargs))
            return SimpleNamespace(samples=noise)
        sampler = SimpleNamespace(sample=sample)
        engine = SimpleNamespace(_pipeline=SimpleNamespace(tex_slat_sampler=sampler))
        params = SimpleNamespace(pipeline_type="1536_cascade",seed=42)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"SPATIALA_TEXTURE_NOISE_SEED":"43"}):
            with texture_noise_probe(tmp,engine,params):
                out=sampler.sample("model",n,concat_cond=shape,cond=torch.ones(1))
            self.assertIs(sampler.sample,sample)
            self.assertIs(received[0][2]["concat_cond"],shape)
            self.assertIs(out.samples,received[0][1])
            report=json.loads((Path(tmp)/"texture-noise-report.json").read_text())
            self.assertTrue(report["complete"])
            self.assertNotEqual(report["original_noise"]["feats"],report["effective_noise"]["feats"])
            self.assertEqual(report["original_noise"]["coords"],report["effective_noise"]["coords"])

    def test_transport_uses_existing_archive(self):
        from runpod.stream_worker import collect_reports
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            attempt=root/"attempt"
            attempt.mkdir()
            (attempt/"texture-noise-report.json").write_text("{}")
            paths, omitted=collect_reports(root,attempt)
            self.assertEqual(omitted,[])
            self.assertEqual([p.name for p in paths],["diagnostics.zip"])
            with zipfile.ZipFile(paths[0]) as z:
                self.assertEqual(z.read("texture-noise-report.json"),b"{}")

    def test_hybrid_scoped_dispatch_and_report(self):
        from contextlib import contextmanager
        n = Sparse(torch.ones(4,3), torch.arange(16).reshape(4,4))
        shape = Sparse(torch.zeros(4,2),n.coords)
        active = []
        @contextmanager
        def context(mode, report):
            self.assertEqual(mode,"hybrid")
            active.append(True)
            try:
                report["attention_calls"].update({"self":3,"cross":4})
                yield
            finally:
                active.pop()
        def sample(model, noise, **kwargs):
            self.assertEqual(active,[True])
            self.assertIs(kwargs["concat_cond"],shape)
            return SimpleNamespace(samples=noise)
        sampler = SimpleNamespace(sample=sample)
        engine = SimpleNamespace(_pipeline=SimpleNamespace(tex_slat_sampler=sampler))
        params = SimpleNamespace(pipeline_type="1536_cascade",seed=42)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "SPATIALA_TEXTURE_NOISE_SEED":"43", "SPATIALA_TEXTURE_ATTN_MODE":"hybrid"}):
            with patch("runpod.texture_noise_probe.texture_attention",side_effect=context):
                with texture_noise_probe(tmp,engine,params):
                    sampler.sample("model",n,concat_cond=shape,cond=torch.ones(1))
            report=json.loads((Path(tmp)/"texture-noise-report.json").read_text())
            self.assertEqual(report["attention_calls"],{"self":3,"cross":4})
            self.assertTrue(report["complete"])
            self.assertEqual(report["texture_attention_mode"],"hybrid")
            self.assertIs(sampler.sample,sample)
            self.assertEqual(active,[])
