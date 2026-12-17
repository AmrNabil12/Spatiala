import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import os
from unittest.mock import patch
import numpy as np
import torch
from runpod.texture_replay_capture import Capture, parse_roi, texture_replay_capture
from runpod.texture_noise_probe import texture_noise_probe

class Sparse:
    def __init__(self,feats,coords):
        self.feats,self.coords=feats,coords
        self.spatial_shape=(8,8,8)
    def replace(self,feats):
        return Sparse(feats,self.coords)

class ReplayCaptureTests(unittest.TestCase):
    def test_roi_and_exact_bits(self):
        coords=torch.tensor([[0,1,2,3],[0,3,2,3],[1,1,2,3],[0,2,2,3]],dtype=torch.int32)
        feats=torch.arange(24,dtype=torch.float32).reshape(4,6).to(torch.bfloat16)
        value=Sparse(feats,coords)
        with tempfile.TemporaryDirectory() as tmp:
            cap=Capture(tmp,parse_roi("1,2,3,3,3,4"))
            cap.sparse("test",value)
            cap.roi(value)
            np.testing.assert_array_equal(np.load(cap.root/"test_feats.npy"),feats.view(torch.uint16).numpy())
            np.testing.assert_array_equal(np.load(cap.root/"raw_roi_coords.npy"),coords[[0,3]].numpy())
            np.testing.assert_array_equal(np.load(cap.root/"raw_roi_feats.npy"),feats.view(torch.uint16).numpy()[[0,3]])
            self.assertTrue(cap.report["roi_complete"])
            self.assertEqual(cap.report["roi_rows"],2)

    def test_capture_sees_effective_noise_and_real_decode(self):
        coords=torch.tensor([[0,1,2,3],[0,2,2,3]],dtype=torch.int32)
        noise=Sparse(torch.zeros(2,3),coords)
        shape=Sparse(torch.ones(2,2),coords)
        guide=Sparse(torch.ones(2,8),coords)
        actual=[]
        def sample(model,noise,**kwargs):
            actual.append(noise.feats.clone())
            return SimpleNamespace(samples=noise)
        def decode(slat,subs):
            return slat
        sampler=SimpleNamespace(sample=sample)
        pipe=SimpleNamespace(tex_slat_sampler=sampler,decode_tex_slat=decode)
        engine=SimpleNamespace(_pipeline=pipe)
        params=SimpleNamespace(pipeline_type="1536_cascade",seed=42)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{
            "SPATIALA_TEXTURE_REPLAY_CAPTURE":"1","SPATIALA_TEXTURE_REPLAY_ROI":"1,2,3,3,3,4",
            "SPATIALA_TEXTURE_NOISE_SEED":"43","SPATIALA_TEXTURE_ATTN_MODE":"native"}):
            with texture_replay_capture(tmp,engine,params), texture_noise_probe(tmp,engine,params):
                result=sampler.sample("model",noise,concat_cond=shape,cond=torch.ones(1))
                out=pipe.decode_tex_slat(result.samples,[guide])
            self.assertIs(out,result.samples)
            self.assertIs(sampler.sample,sample)
            self.assertIs(pipe.decode_tex_slat,decode)
            root=Path(tmp)/"texture-replay"
            report=json.loads((root/"replay-report.json").read_text())
            self.assertTrue(report["complete"])
            np.testing.assert_array_equal(np.load(root/"effective_noise_feats.npy"),actual[0].numpy())
            self.assertFalse(torch.equal(actual[0],noise.feats))
            np.testing.assert_array_equal(np.load(root/"guide_00_feats.npy"),guide.feats.numpy())

    def test_cap_reports_omission(self):
        with tempfile.TemporaryDirectory() as tmp:
            cap=Capture(tmp,parse_roi("1,2,3,3,3,4"),cap=1024)
            self.assertFalse(cap.tensor("too_large",torch.ones(1024),reserve=0))
            self.assertEqual(cap.report["omitted"][0]["name"],"too_large")
            self.assertFalse((cap.root/"too_large.npy").exists())

    def test_delivery(self):
        from runpod.stream_worker import collect_reports
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cap=Capture(root/"attempt",parse_roi("1,2,3,3,3,4"))
            cap.tensor("latent",torch.ones(2,3))
            paths,omitted=collect_reports(root,root/"attempt")
            self.assertEqual(omitted,[])
            with zipfile.ZipFile(paths[-1]) as z:
                self.assertIn("texture-replay/replay-report.json",z.namelist())
                self.assertIn("texture-replay/latent.npy",z.namelist())
