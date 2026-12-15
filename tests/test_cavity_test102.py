"""CPU controls for Test 102; mocked inference is not CUDA validation."""
import contextlib
import hashlib
import tempfile
import types
import unittest
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from runpod import cavity_test102 as t

class Test102(unittest.TestCase):
    def test_request_pinned(self):
        b=dict(schema_version=1,diagnostic=t.MODE,client_job_id='a'*32,source_job_id=t.SOURCE_JOB,source_index_sha256=t.SOURCE_INDEX)
        t.validate_request(b,1)
        for extra in ({'oracle':[]},{'source_job_id':'b'*32},{'source_index_sha256':'0'*64},{'schema_version':True},{'client_job_id':t.SOURCE_JOB}):
            with self.assertRaises(ValueError):t.validate_request(dict(b,**extra),1)

    def test_oracle_hash(self):
        a=t.additions();self.assertEqual(a.shape,(4486,4));self.assertEqual(t.asha(a),t.ADD_SHA)

    def test_matched_noise(self):
        c=np.array([[0,1,1,1],[0,2,2,2],[0,3,3,3],[0,4,4,4]],np.int32);n=np.arange(128,dtype=np.float32).reshape(4,32);a=np.array([[0,2,1,1]],np.int32)
        with patch.object(t,'N',4),patch.object(t,'ADD_N',1),patch.object(t,'additions',return_value=a):
            q,r=t.inputs(dict(coords=c,noise=n),'support_added');self.assertEqual(len(q),5);self.assertEqual(r[[0,2,3,4]].tobytes(),n.tobytes());self.assertEqual(t.inputs(dict(coords=c,noise=n),'support_added')[1].tobytes(),r.tobytes());self.assertEqual(t.inputs(dict(coords=c,noise=n),'full_guidance')[1].tobytes(),n.tobytes())
    def test_duplicate_rejected(self):
        c=np.array([[0,i,i,i] for i in range(4)],np.int32);n=np.zeros((4,32),np.float32)
        with patch.object(t,'N',4),patch.object(t,'ADD_N',1),patch.object(t,'additions',return_value=c[:1]):
            with self.assertRaises(ValueError):t.inputs(dict(coords=c,noise=n),'support_added')
    def test_capture(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32);f=np.array([[0,1,2]],np.int32)
        with tempfile.TemporaryDirectory() as d:
            tr=t.old.Evidence(Path(d)/'ev');r=t.capture(tr,'support_added',v,f);self.assertEqual(r['vertices']['sha256'],t.asha(v));self.assertEqual(r['faces']['sha256'],t.asha(f));self.assertIn('support_added-faces-000.npz',tr.files)
            with self.assertRaises(ValueError):t.capture(tr,'full_guidance',v,np.array([[0,1,3]],np.int32))
    def mock_pipeline(self,mode):
        calls=[];model=types.SimpleNamespace(in_channels=32);c=np.array([[0,i,i,i] for i in range(4)],np.int32);n=np.arange(128,dtype=np.float32).reshape(4,32);a=np.array([[0,2,1,1]],np.int32);cond=dict(cond=np.ones((1,2,3),np.float32),neg_cond=np.zeros((1,2,3),np.float32));v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32);f=np.array([[0,1,2]],np.int32)
        class Sparse:
            def __init__(self,feats,coords):self.feats=feats;self.coords=coords
        class FlowEulerGuidanceIntervalSampler:
            def sample(self,flow,noise,**kwargs):
                calls.append(('sample',len(noise.coords),list(kwargs['guidance_interval'])));return types.SimpleNamespace(samples=Sparse(noise.feats+1,noise.coords))
        sampler=FlowEulerGuidanceIntervalSampler()
        def sample_shape(cond,flow,coords,sampler_params):
            params=dict(t.BASE_PARAMS,**sampler_params);return sampler.sample(flow,Sparse(torch.randn((len(coords),32)),coords),**cond,**params).samples
        def decode(z,r):
            calls.append(('decode',len(z.coords)));self.assertEqual(r,1536);vv=v.copy()
            if mode=='bad_raw':vv[0,0]=.5
            return [types.SimpleNamespace(vertices=torch.from_numpy(vv),faces=torch.from_numpy(f.copy()))],[]
        p=types.SimpleNamespace(low_vram=True,models={'shape_slat_flow_model_1024':model},shape_slat_sampler=sampler,shape_slat_sampler_params=t.BASE_PARAMS,device='cpu',sample_shape_slat=sample_shape,decode_shape_slat=decode)
        engine=types.SimpleNamespace(low_vram=True,_pipeline=p,model_id='mock')
        r=dict(runtime={},cached_revisions={},model_id='mock',raw_mesh={k:dict(shape=list(arr.shape),dtype=arr.dtype.str,sha256=t.asha(arr)) for k,arr in [('vertices',v),('faces',f)]});ref=dict(report=r,coords=c,noise=n,feats=n+(2 if mode=='bad_latent' else 1),cond=cond)
        mods={k:types.ModuleType(k) for k in ('memory_only','trellis2','trellis2.modules','trellis2.modules.sparse','trellis2.modules.attention')};mods['memory_only'].final_shape_decode=contextlib.nullcontext;mods['trellis2.modules.sparse'].SparseTensor=Sparse;mods['trellis2.modules.sparse'].config=types.SimpleNamespace(ATTN='flash_attn');mods['trellis2.modules.attention'].config=types.SimpleNamespace(BACKEND='flash_attn');fork=torch.random.fork_rng;deps=types.SimpleNamespace(runtime_provenance=lambda:{})
        with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,mods),patch.object(t.prior,'dependencies',return_value=deps),patch.object(t,'N',4),patch.object(t,'ADD_N',1),patch.object(t,'additions',return_value=a),patch.object(torch.cuda,'current_device',return_value=0),patch.object(torch.cuda,'empty_cache'),patch.object(torch.random,'fork_rng',side_effect=lambda *a,**kw:fork(devices=[])):
            tr=t.old.Evidence(Path(d)/'ev');mon=types.SimpleNamespace(mark=lambda _:None)
            if mode!='ok':
                with self.assertRaisesRegex(ValueError,'Historical .* replay mismatch'):t.gpu_experiment(engine,ref,tr,mon)
                self.assertEqual(sum(call[0]=='sample' for call in calls),1)
            else:
                result=t.gpu_experiment(engine,ref,tr,mon);self.assertTrue(result['baseline_exact']);self.assertEqual([x['tokens'] for x in result['variants']],[4,4,5]);self.assertEqual(calls,[('sample',4,[.6,1.]),('decode',4),('sample',4,[0.,1.]),('decode',4),('sample',5,[.6,1.]),('decode',5)]);self.assertIn('support_added-vertices-000.npz',tr.files)
    def test_mock_success(self):self.mock_pipeline('ok')
    def test_baseline_latent_gate(self):self.mock_pipeline('bad_latent')
    def test_baseline_mesh_gate(self):self.mock_pipeline('bad_raw')

if __name__=='__main__':unittest.main()
