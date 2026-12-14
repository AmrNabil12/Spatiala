"""CPU simulation of the actual replay control flow; no GPU or network."""
import contextlib
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path
import hashlib

import numpy as np
import torch
from runpod import cavity_test58 as t


def exact(a,b):
    return {'exact':a.dtype==b.dtype and np.array_equal(a,b)}


def high_rng_state(seed,*shapes):
    g=torch.Generator(device='cpu').manual_seed(seed)
    for shape in shapes: torch.randn(shape,generator=g)
    return g.get_state()


class Sparse:
    def __init__(self,feats,coords): self.feats,self.coords=feats,coords
    def replace(self,feats): return Sparse(feats,self.coords)


class Trace:
    def __init__(self):
        self.rows=[]; self.files={}; self.raster=self
    def arrays(self,name,**data): self.files[name]=data
    def layers(self,*args,**kwargs):
        yield np.zeros((1,1)),np.ones((1,1)),None,None,None


class Ref:
    params={'seed':42}
    config=types.SimpleNamespace(views=[types.SimpleNamespace(name='rear')],thresholds=[1])
    def stage(self,name):
        if name=='environment': return {'packages':{},'sources':{},'cached_revisions':{}}
        return {'vertices':3,'faces':1}


class FlowEulerGuidanceIntervalSampler:
    def __init__(self,owner): self.owner=owner
    def sample(self,flow,noise,*args,**kwargs):
        self.owner.seen.append(noise.feats.clone())
        self.owner.draws.append(torch.randn(4))
        self.owner.params.append({k:kwargs[k] for k in t.BASE_PARAMS})
        for step in t.schedule(kwargs):
            self.sample_once(flow,noise,step['t'],step['t_prev'],**kwargs)
        return types.SimpleNamespace(samples=noise)
    def sample_once(self,flow,noise,tt,tp,**kwargs):
        return noise


class Pipeline:
    device='cpu'
    def __init__(self):
        self.models={'shape_slat_flow_model_1024':types.SimpleNamespace(in_channels=2),
            'shape_slat_flow_model_512':types.SimpleNamespace(in_channels=2),
            'sparse_structure_flow_model':types.SimpleNamespace(in_channels=1,resolution=2)}
        self.shape_slat_sampler=FlowEulerGuidanceIntervalSampler(self)
        self.shape_slat_sampler_params=dict(t.BASE_PARAMS)
        self.seen=[]; self.draws=[]; self.params=[]; self.decode_count=0
    def sample_shape_slat(self,cond,model,coords,sampler_params={}):
        return self.shape_slat_sampler.sample(model,Sparse(torch.randn((len(coords),model.in_channels)),coords),**cond,**dict(self.shape_slat_sampler_params,**sampler_params)).samples
    def decode_shape_slat(self,latent,res):
        self.decode_count+=1
        return [types.SimpleNamespace(vertices=np.zeros((3,3)),faces=np.zeros((1,3)))],None


class ReplayTests(unittest.TestCase):
    def fixture(self):
        pipe=Pipeline(); engine=types.SimpleNamespace(low_vram=True,gpu_name='mock Ada',_pipeline=pipe)
        c=np.array([[0,0,0,0],[0,0,0,1]],np.int32)
        g=torch.Generator(device='cpu'); g.set_state(high_rng_state(42,(1,1,2,2,2),(len(c),2)))
        low={'coords':c,'feats':np.zeros((2,2),np.float32)}
        high={'coords':c,'feats':torch.randn((2,2),generator=g).numpy()}
        cond={'cond':np.zeros((1,1),np.float32)}
        deps=types.SimpleNamespace(exact=exact,high_rng_state=high_rng_state,parity=lambda *a:{'passed':True},
            region_metrics=lambda *a:{},compare_regions=lambda *a:{},runtime_provenance=lambda:{'packages':{},'sources':{}},windows=lambda cfg:[])
        modules={name:types.ModuleType(name) for name in ('trellis2','trellis2.modules','trellis2.modules.attention','trellis2.modules.sparse','memory_only')}
        modules['trellis2.modules.attention'].config=types.SimpleNamespace(BACKEND='flash_attn')
        modules['trellis2.modules.sparse'].config=types.SimpleNamespace(ATTN='flash_attn')
        modules['memory_only'].final_shape_decode=contextlib.nullcontext
        trace=Trace(); monitor=types.SimpleNamespace(mark=lambda _:None)
        return engine,(low,high,cond),deps,modules,trace,monitor

    def execute(self,fixture):
        engine,arrays,deps,modules,trace,monitor=fixture
        fork=torch.random.fork_rng
        def cpu_fork(*a,**kw): return fork(devices=[])
        with patch.object(t,'dependencies',return_value=deps),patch.dict(sys.modules,modules), \
             patch.object(torch.cuda,'current_device',return_value=0),patch.object(torch.cuda,'empty_cache'), \
             patch.object(torch,'manual_seed',side_effect=lambda seed:torch.random.default_generator.manual_seed(seed)), \
             patch.object(torch.random,'fork_rng',side_effect=cpu_fork):
            return t.gpu_experiment(engine,Ref(),arrays,trace,monitor)

    def test_request_pinned(self):
        body=dict(schema_version=1,diagnostic=t.MODE,client_job_id='new',source_job_id=t.JOB,source_index_sha256=t.INDEX_SHA)
        t.validate_request(body,1)
        for field,value in [('schema_version',True),('source_job_id','different'),('source_index_sha256','bad'),('client_job_id',t.JOB),('diagnostic','other')]:
            with self.assertRaises(ValueError):t.validate_request(dict(body,**{field:value}),1)
        with self.assertRaises(ValueError):t.validate_request(dict(body,extra=True),1)

    def test_only_sampler_parameter_varies(self):
        fix=self.fixture(); result=self.execute(fix); pipe=fix[0]._pipeline
        self.assertEqual(result,'paired_schedule_intervention_completed')
        self.assertEqual(pipe.decode_count,3)
        for i,label in enumerate(t.VARIANTS):
            self.assertTrue(torch.equal(pipe.seen[i],pipe.seen[0]))
            self.assertTrue(torch.equal(pipe.draws[0],pipe.draws[i]))
            self.assertEqual(pipe.params[i],dict(t.BASE_PARAMS,**t.VARIANTS[label]))
        self.assertTrue(torch.equal(pipe.seen[0],torch.from_numpy(fix[1][1]['feats'])))
        self.assertEqual([x['stage'] for x in fix[4].rows],t.STAGES)
        self.assertEqual(pipe.shape_slat_sampler_params,t.BASE_PARAMS)

    def test_schedule(self):
        base=t.schedule(t.BASE_PARAMS)
        full=t.schedule(dict(t.BASE_PARAMS,**t.VARIANTS['full_guidance']))
        fine=t.schedule(dict(t.BASE_PARAMS,**t.VARIANTS['refined_steps']))
        self.assertEqual((len(base),len(full),len(fine)),(12,12,24))
        self.assertEqual(sum(r['effective_cfg']>1 for r in base),9)
        self.assertEqual(sum(r['effective_cfg']>1 for r in full),12)
        self.assertEqual(sum(r['effective_cfg']>1 for r in fine),17)
        self.assertEqual([(r['t'],r['t_prev']) for r in base],[(r['t'],r['t_prev']) for r in full])

    def test_parameter_gate(self):
        fix=self.fixture(); fix[0]._pipeline.shape_slat_sampler_params['steps']=13
        with self.assertRaises(ValueError): self.execute(fix)
        self.assertEqual(len(fix[0]._pipeline.seen),0)

    def test_latent_gate_stops_before_decode(self):
        fix=self.fixture(); fix[1][1]['feats']+=1
        with self.assertRaises(t.BaselineMismatch): self.execute(fix)
        self.assertEqual(len(fix[0]._pipeline.seen),1)
        self.assertEqual(fix[0]._pipeline.decode_count,0)

    def test_raw_gate_stops_before_alternatives(self):
        fix=self.fixture(); fix[2].parity=lambda *a:{'passed':False}
        with self.assertRaises(t.BaselineMismatch): self.execute(fix)
        self.assertEqual(len(fix[0]._pipeline.seen),1)
        self.assertEqual(fix[0]._pipeline.decode_count,1)

    def test_runtime_gate(self):
        fix=self.fixture(); fix[2].runtime_provenance=lambda:{'packages':{'torch':'different'},'sources':{}}
        with self.assertRaises(t.BaselineMismatch): self.execute(fix)
        self.assertEqual(len(fix[0]._pipeline.seen),0)

    def test_flags(self):
        self.assertEqual(t.FLAGS['SPATIALA_CAVITY_TEST24'],'0')
        self.assertEqual(t.FLAGS['SPATIALA_CAVITY_TEST55'],'0')
        self.assertEqual(t.FLAGS['SPATIALA_CAVITY_TEST58'],'1')
        self.assertEqual(t.FLAGS['SPATIALA_GPU_TIER'],'48')
        self.assertEqual(t.FLAGS['SPATIALA_MEMORY_ONLY'],'1')


if __name__=='__main__': unittest.main()
