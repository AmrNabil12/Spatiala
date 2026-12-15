"""CPU unit tests of the new queue capture. Real CUDA integration not exercised."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from runpod import cavity_test87 as t

class Test87(unittest.TestCase):
    def test_request(self):
        b=dict(schema_version=1,diagnostic=t.MODE,client_job_id='a'*32,input_sha256=next(iter(t.INPUTS)))
        self.assertEqual(len(t.INPUTS),9)
        for sha in t.INPUTS:
            t.validate_request(dict(b,input_sha256=sha),1)
        self.assertIn('fb4001b3ca27329f46f52dacc75da60b55492bc0c9650578a72e5932edadab7f',t.INPUTS)
        self.assertIn('8eea5c6ef852228d6b58e9a9e61e18a73a5b3a92c24e6eeaa5436bfc0373926c',t.INPUTS)
        self.assertIn('042b8d80ef1da14a2396f2793c4a29cdc2b822e38b0f676169283731db5466d6',t.INPUTS)
        for extra in ({'input_sha256':'0'*64},{'truth':'recess'},{'schema_version':True},{'diagnostic':'other'}):
            with self.assertRaises(ValueError):t.validate_request(dict(b,**extra),1)

    def mock_pipeline(self,mode='ok'):
        calls=[]; low=object();high=object(); coords=torch.tensor([[0,40,41,42],[0,41,41,42]],dtype=torch.int32)
        class Sparse:
            def __init__(self,feats,coords):self.feats=feats;self.coords=coords
        def sample(flow,noise,**kwargs):
            calls.append('sample_low' if flow is low else 'sample_high');return types.SimpleNamespace(samples=noise)
        sampler=types.SimpleNamespace(sample=sample)
        def preprocess(im):calls.append('preprocess');return im.convert('RGB')
        def cond(images,res):calls.append(f'cond{res}');return dict(cond=torch.ones((1,2,3)),neg_cond=torch.zeros((1,2,3)))
        def sparse(cond,res,n,params):calls.append('sparse');return coords
        def cascade(c512,c1024,ml,mh,l,r,c,params,limit):
            self.assertEqual((l,r,limit),(512,1536,2**31-1));calls.append('cascade')
            sampler.sample(ml,Sparse(torch.randn((2,3)),coords),steps=12,**c512)
            c=coords.clone()
            if mode=='bad_coord':c[0,1]=96
            z=sampler.sample(mh,Sparse(torch.randn((2,3)),c),steps=12,**c1024).samples
            return z,(1408 if mode=='fallback' else 1536)
        V=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32);F=np.array([[0,1,2]],np.int32)
        def decode(z,r):
            calls.append('decode');self.assertEqual(r,1536);v=V.copy()
            if mode=='mismatch' and calls.count('decode')==2:v[0,0]=.01
            return [types.SimpleNamespace(vertices=torch.from_numpy(v),faces=torch.from_numpy(F.copy()))],[]
        p=types.SimpleNamespace(low_vram=True,models={'shape_slat_flow_model_512':low,'shape_slat_flow_model_1024':high},shape_slat_sampler=sampler,
            preprocess_image=preprocess,get_cond=cond,sample_sparse_structure=sparse,sample_shape_slat_cascade=cascade,decode_shape_slat=decode,device='cpu',sparse_structure_sampler_params={},shape_slat_sampler_params={})
        engine=types.SimpleNamespace(low_vram=True,_pipeline=p,model_id='mock')
        mods={n:types.ModuleType(n) for n in ('memory_only','trellis2','trellis2.modules','trellis2.modules.sparse','runpod.server')}
        mods['memory_only'].final_shape_decode=contextlib.nullcontext;mods['trellis2.modules.sparse'].SparseTensor=Sparse;mods['runpod.server'].sparse_structure_attention=lambda *a,**kw:contextlib.nullcontext()
        original_fork=torch.random.fork_rng; deps=types.SimpleNamespace(runtime_provenance=lambda:{})
        with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,mods),patch.object(t.prior,'dependencies',return_value=deps),patch.object(torch.cuda,'current_device',return_value=0),patch.object(torch.cuda,'empty_cache'),patch.object(torch.random,'fork_rng',side_effect=lambda *a,**kw:original_fork(devices=[])):
            trace=t.Evidence(Path(d)/'evidence');monitor=types.SimpleNamespace(mark=lambda _:None)
            if mode!='ok':
                with self.assertRaises(ValueError):t.gpu_experiment(engine,Image.new('RGBA',(8,8)),trace,monitor)
                self.assertIs(sampler.sample,sample)
                if mode in ('fallback','bad_coord'):self.assertNotIn('decode',calls)
            else:
                r=t.gpu_experiment(engine,Image.new('RGBA',(8,8)),trace,monitor)
                self.assertEqual(calls,['preprocess','cond512','cond1024','sparse','cascade','sample_low','sample_high','decode','decode']);self.assertTrue(r['raw_replay_exact']);self.assertEqual(r['decoded_resolution'],1536)
                self.assertIn('high-noise.npz',trace.files);self.assertIn('cond-1024.npz',trace.files)
                self.assertEqual(r['raw_mesh']['vertices']['sha256'],hashlib.sha256(V.tobytes()).hexdigest());self.assertIs(sampler.sample,sample)
    def test_mock_success(self):self.mock_pipeline()
    def test_mock_fallback(self):self.mock_pipeline('fallback')
    def test_mock_invalid_coord(self):self.mock_pipeline('bad_coord')
    def test_mock_replay_failure(self):self.mock_pipeline('mismatch')

    def test_archive_roundtrip(self):
        rng=np.random.default_rng(42);v=rng.normal(size=(12000,3)).astype(np.float32);f=rng.integers(len(v),size=(17000,3),dtype=np.int32)
        with tempfile.TemporaryDirectory() as d,patch.object(t.prior,'CHUNK_ROWS',2000):
            root=Path(d);trace=t.Evidence(root/'ev');layout=t.prior.capture_mesh(trace,'baseline',v,f)
            common=dict(job_id='a'*32,attempt_id='b'*32,input_sha256=next(iter(t.INPUTS)),request_fingerprint='fp',diagnostic=t.MODE,revision='rev',complete=True,outcome='baseline_capture_completed',spec=t.SPEC)
            idx=trace.finish(dict(common,decoded_resolution=1536,raw_replay_exact=True,raw_mesh=layout))
            mem={'observed_within_budget':True};manifest=dict(common,status='diagnostic_completed',device_memory=mem,index_sha256=idx)
            (trace.directory/'device-memory.json').write_text(json.dumps(mem));(trace.directory/'diagnostic-manifest.json').write_text(json.dumps(manifest));receipt=root/'job-receipt.json';receipt.write_text(json.dumps(dict(common,client_job_id=common['job_id'])))
            parts=t.prior.package_parts(trace.directory,receipt,root,common['attempt_id'],limit=1024**2+180000)
            self.assertGreater(len(parts),1)
            with self.assertRaisesRegex(ValueError,'Incomplete archive set'):t.reconstruct(parts[:-1],root/'bad')
            self.assertFalse((root/'bad').exists())
            t.reconstruct(list(reversed(parts)),root/'result')
            for k,arr in [('vertices',v),('faces',f)]:self.assertEqual(np.load(root/'result'/f'baseline-{k}.npy').tobytes(),arr.tobytes())
            self.assertTrue((root/'result'/'VERIFIED').exists())
    def test_storage_limit(self):
        with tempfile.TemporaryDirectory() as d,patch.object(t,'BUDGET',1024**2+10):
            trace=t.Evidence(Path(d)/'ev')
            with self.assertRaises(ValueError):trace.save('oversize.txt',b'x'*11)

if __name__=='__main__':unittest.main()
