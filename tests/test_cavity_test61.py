"""CPU tests: spatial intervention and decoder replay control flow, no CUDA."""
import contextlib
import json
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from runpod import cavity_test61 as t


class Sparse:
    def __init__(self, feats, coords): self.feats,self.coords=feats,coords


class Trace:
    def __init__(self): self.rows=[]; self.files={}; self.identity={}; self.raster=self; self.depth=0
    def arrays(self,name,**arrays): self.files[name]=arrays
    def layers(self,*args,**kwargs): yield np.full((2,2),self.depth),np.ones((2,2)),None,None,None


def fixture():
    # Synthetic sparse support with exactly the real neighborhood counts;
    # chosen from a dense Chebyshev box around the exact oracle ancestors.
    seeds=np.asarray(t.CAP_ANCESTORS,np.int32)
    cells=np.array([[0,x,y,z] for x in range(3,14) for y in range(85,96) for z in range(40,54)],np.int32)
    dist=t.locality(cells)
    keep=np.concatenate([np.flatnonzero(dist==0),np.flatnonzero(dist==1)[:78],np.flatnonzero((dist>=2)&(dist<=3))[:242],np.flatnonzero(dist>3)[:15]])
    c=cells[keep]; dist=t.locality(c)
    a=np.zeros((len(c),2),np.float32); b=np.ones_like(a)
    trace=Trace(); seen=[]
    def decode(latent,res):
        seen.append((latent.feats.numpy().copy(),latent.coords.numpy().copy(),res))
        trace.depth=float(latent.feats.numpy().mean())
        return [types.SimpleNamespace(vertices=np.zeros((3,3)),faces=np.zeros((1,3)))],None
    engine=types.SimpleNamespace(low_vram=True,gpu_name='mock Ada',_pipeline=types.SimpleNamespace(device='cpu',decode_shape_slat=decode))
    def stage(name):
        if name=='environment': return {'packages':{},'sources':{},'cached_revisions':{}}
        return {'vertices':3,'faces':1}
    ref=types.SimpleNamespace(stage=stage,config=types.SimpleNamespace(views=[types.SimpleNamespace(name='rear')],thresholds=[.004]))
    guide=types.SimpleNamespace(base={'coords':c,'feats':a},guide={'coords':c,'feats':b},stage=stage,
        raw=lambda name,view:(np.full((2,2),0. if name=='baseline' else 1.),np.ones((2,2))))
    deps=types.SimpleNamespace(exact=lambda a,b:{'exact':bool(np.array_equal(a,b) and a.dtype==b.dtype)},
        runtime_provenance=lambda:{'packages':{},'sources':{}},windows=lambda cfg:[],
        region_metrics=lambda *a:{},compare_regions=lambda *a:{},depth_comparison=lambda a,b:{'same':bool(np.array_equal(a,b))},parity=lambda *a:{'exact':True})
    modules={name:types.ModuleType(name) for name in ('trellis2','trellis2.modules','trellis2.modules.sparse','memory_only')}
    modules['trellis2.modules.sparse'].SparseTensor=Sparse; modules['memory_only'].final_shape_decode=contextlib.nullcontext
    return engine,ref,guide,trace,seen,deps,modules,dist


def execute(f):
    engine,ref,guide,trace,seen,deps,modules,dist=f
    fork=torch.random.fork_rng
    with patch.object(t,'dependencies',return_value=deps),patch.dict(sys.modules,modules),patch.object(torch.cuda,'current_device',return_value=0),patch.object(torch.cuda,'empty_cache'),patch.object(torch.random,'fork_rng',side_effect=lambda *a,**kw:fork(devices=[])):
        return t.gpu_experiment(engine,ref,guide,trace,types.SimpleNamespace(mark=lambda _:None))


class Tests(unittest.TestCase):
    def test_variant_mask(self):
        f=fixture(); base=f[2].base['feats']; guide=f[2].guide['feats']; d=f[-1]
        for k,r in [('local0',0),('local1',1),('local3',3)]:
            a,m=t.intervene(k,base,guide,d); self.assertTrue(np.array_equal(a[d<=r],guide[d<=r])); self.assertTrue(np.array_equal(a[d>r],base[d>r])); self.assertEqual(m['changed_tokens'],int((d<=r).sum()))
        a,m=t.intervene('reverse3',base,guide,d); self.assertTrue(np.array_equal(a[d<=3],base[d<=3])); self.assertTrue(np.array_equal(a[d>3],guide[d>3]))
        a,_=t.intervene('global_extrap2',base,guide,d); self.assertTrue(np.array_equal(a,2*guide-base)); self.assertTrue(np.all(base==0)); self.assertTrue(np.all(guide==1))

    def test_locality(self):
        f=fixture(); d=f[-1]; self.assertEqual([int((d<=r).sum()) for r in (0,1,3)],[20,98,340])
        with self.assertRaises(ValueError): t.locality(f[2].base['coords'][1:])

    def test_decode_only(self):
        f=fixture(); self.assertEqual(execute(f),'paired_decoder_intervention_completed')
        self.assertEqual(len(f[4]),7); self.assertEqual([r['stage'] for r in f[3].rows],t.STAGES)
        for (feats,coords,res),name in zip(f[4],t.VARIANTS):
            expected,_=t.intervene(name,f[2].base['feats'],f[2].guide['feats'],f[-1]); self.assertTrue(np.array_equal(feats,expected)); self.assertTrue(np.array_equal(coords,f[2].base['coords'])); self.assertEqual(res,1536)

    def test_baseline_gate(self):
        f=fixture(); f[2].raw=lambda *a:(np.full((2,2),3.),np.ones((2,2)))
        with self.assertRaises(t.BaselineMismatch): execute(f)
        self.assertEqual(len(f[4]),1)

    def test_guided_gate(self):
        f=fixture(); f[2].raw=lambda name,view:(np.full((2,2),0. if name=='baseline' else 3.),np.ones((2,2)))
        with self.assertRaises(t.BaselineMismatch): execute(f)
        self.assertEqual(len(f[4]),2)

    def test_runtime_gate(self):
        f=fixture(); f[5].runtime_provenance=lambda:{'packages':{'torch':'other'},'sources':{}}
        with self.assertRaises(t.BaselineMismatch): execute(f)
        self.assertEqual(len(f[4]),0)

    def test_manifest_and_request(self):
        m=dict(status='diagnostic_completed',diagnostic='cavity-high-shape-schedule-test58',outcome='paired_schedule_intervention_completed',complete=True,job_id=t.GUIDE_JOB,attempt_id=t.GUIDE_ATTEMPT,revision=t.GUIDE_REVISION,index_sha256=t.GUIDE_INDEX,request_fingerprint=t.GUIDE_FINGERPRINT,source_job_id=t.JOB,source_index_sha256=t.INDEX_SHA,profile_prefix=f'queue-jobs/{t.GUIDE_JOB}/attempts/{t.GUIDE_ATTEMPT}/cavity-test58/',device_memory={'observed_within_budget':True})
        t.validate_manifest58(m)
        for key in ('index_sha256','request_fingerprint','profile_prefix','complete'):
            with self.assertRaises(ValueError): t.validate_manifest58(dict(m,**{key:'invalid'}))
        body=dict(schema_version=1,diagnostic=t.MODE,client_job_id='new',source_job_id=t.JOB,source_index_sha256=t.INDEX_SHA); t.validate_request(body,1)
        with self.assertRaises(ValueError): t.validate_request(dict(body,client_job_id=t.GUIDE_JOB),1)
        self.assertEqual(t.FLAGS['SPATIALA_CAVITY_TEST58'],'0'); self.assertEqual(t.FLAGS['SPATIALA_CAVITY_TEST61'],'1')

if __name__=='__main__': unittest.main()
