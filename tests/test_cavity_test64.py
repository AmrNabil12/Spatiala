"""CPU validation of generic projection, voting, masks and decoder replay gates."""
import contextlib
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from runpod import cavity_test64 as t


def support():
    return np.array([[0,x,y,z] for x in range(40,56) for y in range(40,56) for z in range(40,56)],np.int32)


class Tests(unittest.TestCase):
    def test_atlas_coverage_and_holdout(self):
        a=t.atlas_views(); self.assertEqual(len(a),24); self.assertEqual(sum(h for _,h,_ in a),6)
        self.assertEqual(len({n for n,_,_ in a}),24)
        self.assertEqual(len({tuple(np.round(v[0][2,:3],10)) for _,_,v in a}),24)
        corners=np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])
        for _,_,(m,w,h,near,far) in a:
            q=corners@m[:,:3].T+m[:,3]
            self.assertTrue(np.all((q[:,:2]>0)&(q[:,:2]<w)))
            self.assertTrue(np.all((q[:,2]>near)&(q[:,2]<far)))
            basis=m[:,:3]/np.linalg.norm(m[:,:3],axis=1)[:,None]
            self.assertTrue(np.allclose(basis@basis.T,np.eye(3)))

    def test_projection(self):
        c=support(); g=t.coordinate_grid(c)
        for _,_,(m,w,h,_,_) in t.atlas_views():
            # Inverse projection, points lie near object center in occupied cells.
            y=np.array([h//2,h//2+2]); x=np.array([w//2,w//2+2]); d=np.array([2.001,2.01]);
            xyz=(np.column_stack([x+.5,y+.5,d])-m[:,3])@np.linalg.inv(m[:,:3]).T
            ids=t.project_ids(m,y,x,d,g)
            self.assertTrue(np.all(ids>=0)); self.assertTrue(np.array_equal(c[ids,1:],np.floor((xyz+.5)*96)))
        with self.assertRaises(ValueError): t.coordinate_grid(np.vstack([c,c[0]]))

    def test_votes_ignore_missing_and_shallow(self):
        c=support(); g=t.coordinate_grid(c); m=np.column_stack([np.eye(3)*1024,[-.5,-.5,0.]])
        a=np.array([[0.,0.],[0.,np.inf]],np.float32); b=np.array([[.005,.005],[.001,0]],np.float32); s=np.array([[.005,.007],[.001,np.inf]],np.float32)
        av,sv,ev,stats=t.votes_for_view(m,(a,s),(b,s),g,len(c))
        self.assertEqual(av.sum(),2); self.assertEqual(sv.sum(),1); self.assertEqual(stats['paired_finite'],3); self.assertEqual(stats['mapped_gain_pixels'],2)
        self.assertEqual(len(ev['token_id']),2)
        av,sv,ev,stats=t.votes_for_view(m,(a,s),(b,s),t.coordinate_grid(c[:1]),1)
        self.assertEqual(av.sum(),0); self.assertTrue(np.all(ev['token_id']==-1))

    def test_vote_consensus_and_radius(self):
        c=support();g=t.coordinate_grid(c); k=g[48,48,48]; v=np.zeros((3,len(c)),np.int64)
        v[0,k]=4; seeds,mask=t.select_mask(v,c,g); self.assertEqual(mask.sum(),0)
        v[1,k]=1; seeds,mask=t.select_mask(v,c,g); self.assertEqual(seeds.sum(),1); self.assertEqual(mask.sum(),27)
        self.assertTrue(np.array_equal(mask,np.max(np.abs(c[:,1:]-c[k,1:]),axis=1)<=1))
        with self.assertRaises(ValueError): t.select_mask(np.ones_like(v)*4,c,g)

    def test_intervention_fixed_other_features(self):
        a=np.zeros((50,2),np.float32);b=np.ones_like(a); m=np.arange(50)%7==0
        x,i=t.intervene('atlas_multi',a,b,{'atlas_multi':m}); self.assertTrue(np.array_equal(x[m],b[m]));self.assertTrue(np.array_equal(x[~m],a[~m])); self.assertEqual(i['changed_tokens'],int(m.sum())); self.assertTrue(np.all(a==0));self.assertTrue(np.all(b==1))

    def test_atlas_metrics(self):
        a=np.array([[0,1],[2,np.inf]],np.float32); b=np.array([[.005,np.inf],[1.995,3]],np.float32)
        d=t.compare_atlas((a,a),(b,b)); self.assertEqual(d['deeper_6vox'],1);self.assertEqual(d['shallower_6vox'],1);self.assertEqual(d['baseline_only'],1);self.assertEqual(d['current_only'],1)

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
            self.assertEqual(t.gpu_experiment(engine,ref,guide,trace,types.SimpleNamespace(mark=lambda _:None)),'paired_atlas_intervention_completed')
        self.assertEqual(len(seen),4);self.assertEqual([r['stage'] for r in rows],t.STAGES)
        self.assertEqual(sum(n.startswith('proposal-') for n in files),18);self.assertEqual(files['atlas-proposals.npz']['all_votes'].shape,(18,len(c)))
        for i,k in ((2,'atlas_multi'),(3,'atlas_backing')):
            mask=files['atlas-proposals.npz'][k]; self.assertTrue(np.array_equal(seen[i][mask],b[mask]));self.assertTrue(np.array_equal(seen[i][~mask],a[~mask]))

    def test_mock_decode_only(self): self.run_mock()
    def test_mock_baseline_gate(self): self.run_mock(True)

if __name__=='__main__':unittest.main()
