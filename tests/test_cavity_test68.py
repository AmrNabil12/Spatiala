"""CPU validation of lossless atlas capture and decoder replay gates."""
import contextlib
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from runpod import cavity_test68 as t


def support():
    return np.array([[0,x,y,z] for x in range(40,56) for y in range(40,56) for z in range(40,56)],np.int32)


class Tests(unittest.TestCase):
    def test_capture_preserves_infinity(self):
        import io
        a=np.array([[1,np.inf],[2,3]],np.float32); b=np.array([[2,np.inf],[3,np.inf]],np.float32)
        files={}
        def save(n,**arr):
            f=io.BytesIO(); np.savez_compressed(f,**arr); f.seek(0)
            with np.load(f,allow_pickle=False) as z: files[n]={k:z[k] for k in z.files}
        info=t.capture_layers(types.SimpleNamespace(arrays=save),'baseline','view',a,b,(2,2))
        self.assertEqual(info['first_hits'],3); self.assertEqual(info['second_hits'],2)
        self.assertTrue(np.array_equal(a,files['baseline-atlas-view.npz']['depth']))
        self.assertTrue(np.array_equal(b,files['baseline-atlas-view.npz']['second']))

    def test_invalid_depth_rejected(self):
        trace=types.SimpleNamespace(arrays=lambda *a,**kw: self.fail('unexpected save'))
        a=np.array([[1,np.inf]],np.float32); b=np.array([[2,3]],np.float32)
        with self.assertRaises(ValueError): t.capture_layers(trace,'baseline','view',a,b,(1,2))
        for bad in (np.nan,-np.inf):
            a[0,0]=bad; b[0,1]=np.inf
            with self.assertRaises(ValueError): t.capture_layers(trace,'baseline','view',a,b,(1,2))
        with self.assertRaises(ValueError): t.capture_layers(trace,'baseline','view',a.astype(np.float64),b,(1,2))

    def run_mock(self, fail=False):
        c=support(); a=np.zeros((len(c),2),np.float32);b=np.ones_like(a)
        seen=[]; rows=[]; files={}; state={'variant':0}
        class Sparse:
            def __init__(self,feats,coords):self.feats,self.coords=feats,coords
        class Trace:
            def __init__(self): self.rows=rows; self.identity={}; self.raster=self
            def arrays(self,n,**arr): files[n]=arr
            def layers(self,vs,fs,views,**kw):
                for mat,w,h,_,_ in views:
                    d=np.zeros((h,w),np.float32)
                    if mat[2,3]==2.: d[:]=2.
                    if state['variant']>0: d+=.005
                    yield d,d+.005,None,None,None
        trace=Trace()
        def decode(z,r):
            state['variant']=len(seen);seen.append(z.feats.numpy().copy());return [types.SimpleNamespace(vertices=np.zeros((3,3)),faces=np.zeros((1,3)))],None
        engine=types.SimpleNamespace(low_vram=True,gpu_name='mock Ada',_pipeline=types.SimpleNamespace(device='cpu',decode_shape_slat=decode))
        def stage(name):return {'packages':{},'sources':{},'cached_revisions':{}} if name=='environment' else {'vertices':3,'faces':1}
        hist=(np.column_stack([np.eye(3),np.zeros(3)]),2,2,0,1)
        ref=types.SimpleNamespace(stage=stage,config=types.SimpleNamespace(views=[types.SimpleNamespace(name='rear')],thresholds=[.004]))
        def raw(name,view):
            d=np.full((2,2),3. if fail else (0 if name=='baseline' else .005),np.float32);return d,d+.005
        guide=types.SimpleNamespace(base={'coords':c,'feats':a},guide={'coords':c,'feats':b},stage=stage,raw=raw)
        deps=types.SimpleNamespace(exact=lambda a,b:{'exact':bool(np.array_equal(a,b) and a.dtype==b.dtype)},runtime_provenance=lambda:{'packages':{},'sources':{}},windows=lambda cfg:[hist],region_metrics=lambda *a:{},compare_regions=lambda *a:{},depth_comparison=lambda a,b:{},parity=lambda *a:{'exact':True})
        modules={n:types.ModuleType(n) for n in ('trellis2','trellis2.modules','trellis2.modules.sparse','memory_only')};modules['trellis2.modules.sparse'].SparseTensor=Sparse;modules['memory_only'].final_shape_decode=contextlib.nullcontext
        # Crop the synthetic atlas to central two pixels while preserving camera scale.
        atlas=[]
        for n,h,(m,w,ht,near,far) in t.atlas_views():
            m=m.copy();m[:2,3]-=w/2-1; atlas.append((n,h,(m,2,2,near,far)))
        fork=torch.random.fork_rng
        with patch.object(t,'dependencies',return_value=deps),patch.object(t,'atlas_views',return_value=atlas),patch.dict(sys.modules,modules),patch.object(torch.cuda,'current_device',return_value=0),patch.object(torch.cuda,'empty_cache'),patch.object(torch.random,'fork_rng',side_effect=lambda *a,**kw:fork(devices=[])):
            if fail:
                with self.assertRaises(t.BaselineMismatch): t.gpu_experiment(engine,ref,guide,trace,types.SimpleNamespace(mark=lambda _:None))
                self.assertEqual(len(seen),1);return
            self.assertEqual(t.gpu_experiment(engine,ref,guide,trace,types.SimpleNamespace(mark=lambda _:None)),'paired_atlas_capture_completed')
        self.assertEqual(len(seen),2); self.assertEqual([r['stage'] for r in rows],t.STAGES)
        self.assertEqual(sum('-atlas-' in n for n in files),48)
        self.assertTrue(np.array_equal(seen[0],a)); self.assertTrue(np.array_equal(seen[1],b))
        self.assertFalse(any(n.startswith('proposal-') for n in files))
        for variant in t.VARIANTS:
            row=next(r for r in rows if r['stage']==variant+'_raw')
            self.assertEqual(len(row['atlas']),24)
            self.assertEqual(sum(v['heldout'] for v in row['atlas'].values()),6)
            for n,info in row['atlas'].items():
                evidence=files[variant+'-atlas-'+n+'.npz']
                self.assertEqual(t.array_sha(evidence['depth']),info['depth_sha256'])
                self.assertEqual(t.array_sha(evidence['second']),info['second_sha256'])

    def test_mock_decode_only(self): self.run_mock()
    def test_mock_baseline_gate(self): self.run_mock(True)

if __name__=='__main__':unittest.main()
