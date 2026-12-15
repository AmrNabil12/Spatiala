"""CPU controls; does not execute CUDA or the real diffusion model."""
import contextlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from runpod import cavity_test107 as t

class Test107(unittest.TestCase):
    def fixture(self):
        base=np.array([[0,1,1,1],[0,2,2,2]],np.int32)
        added=np.array([[0,3,3,33],[0,3,3,34],[0,3,3,35],[0,3,3,42]],np.int32)
        c=np.concatenate([base,added]);n=np.arange(len(c)*32,dtype=np.float32).reshape(-1,32);f=n+1;expected=c[[0,1,3,5]]
        ref=dict(thick_coords=c,thick_noise=n,thick_feats=f,base=dict(coords=base,noise=n[:2].copy(),cond=dict(cond=np.ones((1,2,3),np.float32),neg_cond=np.zeros((1,2,3),np.float32)),report={'model_id':'mock'}))
        return ref,added,expected
    def test_request_pinned(self):
        b=dict(schema_version=1,diagnostic=t.MODE,client_job_id='a'*32,source_job_id=t.SOURCE_JOB,source_index_sha256=t.SOURCE_INDEX);t.validate_request(b,1)
        for extra in ({'layers':[1]},{'source_job_id':t.previous.SOURCE_JOB},{'client_job_id':t.SOURCE_JOB},{'schema_version':True}):
            with self.assertRaises(ValueError):t.validate_request(dict(b,**extra),1)
    def test_thin_mask_and_exact_bytes(self):
        ref,added,expected=self.fixture()
        with patch.object(t.previous,'N',2),patch.object(t.previous,'ADD_N',4),patch.object(t.previous,'additions',return_value=added),patch.object(t,'THIN_N',4),patch.object(t,'THIN_SHA',t.asha(expected)):
            q,n,f=t.thin_inputs(ref);np.testing.assert_array_equal(q,expected);np.testing.assert_array_equal(n,ref['thick_noise'][[0,1,3,5]]);np.testing.assert_array_equal(f,ref['thick_feats'][[0,1,3,5]])
            ref['base']['noise'][0,0]+=1
            with self.assertRaisesRegex(ValueError,'noise mismatch'):t.thin_inputs(ref)
    def test_real_oracle_layers(self):
        a=t.previous.additions();thin=a[np.isin(a[:,3],t.LAYERS)];self.assertEqual(len(thin),1336);self.assertEqual(t.asha(thin),'181c5a3cd6d675a56deb4396365ff35a0ca948a6d7d298c7f22fb1e557d42197')
    def test_capture_invalid_face(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32);f=np.array([[0,1,2]],np.int32)
        with tempfile.TemporaryDirectory() as d:
            tr=t.old.Evidence(Path(d)/'ev');r=t.capture(tr,'center_decode',v,f);self.assertEqual(r['faces']['sha256'],t.asha(f))
            with self.assertRaises(ValueError):t.capture(tr,'center_resample',v,np.array([[0,1,3]],np.int32))
    def mock_pipeline(self,bad):
        ref,added,expected=self.fixture();calls=[];model=types.SimpleNamespace(in_channels=32);v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32);f=np.array([[0,1,2]],np.int32)
        class Sparse:
            def __init__(self,feats,coords):self.feats=feats;self.coords=coords
        class FlowEulerGuidanceIntervalSampler:
            def sample(self,flow,noise,**kwargs):
                calls.append(('sample',len(noise.coords)));return types.SimpleNamespace(samples=Sparse(noise.feats+2,noise.coords))
        sampler=FlowEulerGuidanceIntervalSampler()
        def sample_shape(cond,flow,coords,sampler_params):
            params=dict(t.BASE_PARAMS,**sampler_params);return sampler.sample(flow,Sparse(torch.randn((len(coords),32)),coords),**cond,**params).samples
        def decode(z,r):
            calls.append(('decode',len(z.coords)));self.assertEqual(r,1536);vv=v.copy()
            if bad:vv[0,0]=.5
            return [types.SimpleNamespace(vertices=torch.from_numpy(vv),faces=torch.from_numpy(f.copy()))],[]
        p=types.SimpleNamespace(low_vram=True,models={'shape_slat_flow_model_1024':model},shape_slat_sampler=sampler,shape_slat_sampler_params=t.BASE_PARAMS,device='cpu',sample_shape_slat=sample_shape,decode_shape_slat=decode)
        engine=types.SimpleNamespace(low_vram=True,_pipeline=p,model_id='mock')
        ref['report']=dict(runtime={},cached_revisions={},variants=[dict(raw_mesh={k:dict(shape=list(arr.shape),dtype=arr.dtype.str,sha256=t.asha(arr)) for k,arr in [('vertices',v),('faces',f)]})])
        mods={k:types.ModuleType(k) for k in ('memory_only','trellis2','trellis2.modules','trellis2.modules.sparse','trellis2.modules.attention')};mods['memory_only'].final_shape_decode=contextlib.nullcontext;mods['trellis2.modules.sparse'].SparseTensor=Sparse;mods['trellis2.modules.sparse'].config=types.SimpleNamespace(ATTN='flash_attn');mods['trellis2.modules.attention'].config=types.SimpleNamespace(BACKEND='flash_attn');fork=torch.random.fork_rng;deps=types.SimpleNamespace(runtime_provenance=lambda:{})
        with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,mods),patch.object(t.prior,'dependencies',return_value=deps),patch.object(t.previous,'N',2),patch.object(t.previous,'ADD_N',4),patch.object(t.previous,'additions',return_value=added),patch.object(t,'THIN_N',4),patch.object(t,'THIN_SHA',t.asha(expected)),patch.object(torch.cuda,'current_device',return_value=0),patch.object(torch.cuda,'empty_cache'),patch.object(torch.random,'fork_rng',side_effect=lambda *a,**kw:fork(devices=[])):
            tr=t.old.Evidence(Path(d)/'ev');mon=types.SimpleNamespace(mark=lambda _:None)
            if bad:
                with self.assertRaisesRegex(ValueError,'Historical thick raw mesh replay mismatch'):t.gpu_experiment(engine,ref,tr,mon)
                self.assertEqual(calls,[('decode',6)])
            else:
                result=t.gpu_experiment(engine,ref,tr,mon);self.assertTrue(result['baseline_exact']);self.assertEqual(calls,[('decode',6),('decode',4),('sample',4),('decode',4)]);self.assertIn('center_resample-faces-000.npz',tr.files);self.assertIn('thin-inputs.npz',tr.files)
    def test_mock_success(self):self.mock_pipeline(False)
    def test_mock_exact_replay_gate(self):self.mock_pipeline(True)
if __name__=='__main__':unittest.main()
