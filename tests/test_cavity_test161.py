"""CPU tests: exact pinned arrays, replay gates, local capture, budget and mocked staging."""
import contextlib,hashlib,json,os,tempfile,types,sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from runpod import cavity_test161 as t

class Test161(unittest.TestCase):
    def data(self):
        p=os.getenv('SPATIALA_TEST161_BUNDLE')
        if not p:self.skipTest('Set SPATIALA_TEST161_BUNDLE')
        return t.load_bundle(Path(p))
    def test_pinned_input_and_locality(self):
        raw,m,data=self.data();self.assertEqual(t.sha(raw),t.MANIFEST_SHA);variants=t.make_variants(m,data);c,f=data['baseline'];q,g=data['image70'];lookup={tuple(x):i for i,x in enumerate(q)};ix=np.array([lookup[tuple(x)] for x in c]);new=np.ones(len(q),bool);new[ix]=False
        self.assertEqual(int(new.sum()),1176)
        for name,n in [('local0',21147),('local1',20397),('local3',19163)]:
            cc,ff=variants[name];self.assertTrue(np.array_equal(cc,q));self.assertTrue(np.array_equal(ff[new],g[new]));self.assertEqual(int(np.all(ff[ix]==f,axis=1).sum()),n);self.assertEqual(t.asha(ff),m['variants'][name]['latent_sha256'])
    def test_bundle_rejects_modified(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.zip';p.write_bytes(b'wrong')
            with self.assertRaises(ValueError):t.verify_bundle(p)
    def test_variant_gate(self):
        _,m,data=self.data();m['variants']['local1']['retained']-=1
        with self.assertRaisesRegex(ValueError,'Local latent mismatch'):t.make_variants(m,data)
    def test_safe_policy(self):
        for total in (50867404800,47667740672):t.safe_policy(dict(name='NVIDIA RTX 6000 Ada Generation',tier=48,total_bytes=total,budget_bytes=min(48000000000,total-512*1024**2)))
        for p in (dict(name='RTX 6000 Ada',tier=48,total_bytes=47667740672,budget_bytes=48000000000),dict(name='RTX 4090',tier=24,total_bytes=25769803776,budget_bytes=23000000000)):
            with self.assertRaises(ValueError):t.safe_policy(p)
    def test_request(self):
        b=dict(schema_version=1,diagnostic=t.MODE,client_job_id='a'*32,input_sha256=t.BUNDLE_SHA);t.validate_request(b,1)
        for x in ({'schema_version':True},{'diagnostic':'production'},{'client_job_id':'../escape'},{'input_sha256':'0'*64}):
            with self.assertRaises(ValueError):t.validate_request(dict(b,**x),1)
    def test_capture_and_native_integrity(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32);f=np.array([[0,1,2]],np.int32)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);trace=types.SimpleNamespace(arrays=lambda name,**a:np.savez_compressed(folder/name,**a));r=t.capture_raw(trace,'local0',v,f);t.validate_chunks(folder,{'variants':[{}, {}, {'raw_mesh':r}]});self.assertEqual(r['vertices']['sha256'],t.asha(v));np.savez_compressed(folder/'local0-vertices-000.npz',data=v+1)
            with self.assertRaisesRegex(ValueError,'aggregate checksum'):t.validate_chunks(folder,{'variants':[{}, {}, {'raw_mesh':r}]})
            with self.assertRaisesRegex(ValueError,'Invalid mesh data'):t.capture_raw(trace,'local1',v,np.array([[0,1,3]],np.int32))
    def test_replay_gate(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32);f=np.array([[0,1,2]],np.int32);m={'raw':{'baseline':{k:dict(shape=list(a.shape),dtype=a.dtype.str,sha256=t.asha(a)) for k,a in [('vertices',v),('faces',f)]}}}
        old=t.prior.prior.old
        with patch.object(old,'host',side_effect=lambda a:np.asarray(a),create=True),patch.object(old,'native_hash',side_effect=t.asha,create=True):
            t.check_replay(m,'baseline',v,f)
            with self.assertRaisesRegex(ValueError,'Historical raw replay mismatch'):t.check_replay(m,'baseline',v+1,f)
    def test_mock_decoder_replays_before_edits(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32);f=np.array([[0,1,2]],np.int32);spec={k:dict(shape=list(a.shape),dtype=a.dtype.str,sha256=t.asha(a)) for k,a in [('vertices',v),('faces',f)]};runtime={'packages':{},'sources':{}};m=dict(raw={'baseline':spec,'image70':spec},runtime=runtime)
        class Array:
            def __init__(self,a):self.a=a
            def to(self,_):return self
            def __array__(self,dtype=None):return np.asarray(self.a,dtype=dtype)
        mods={n:types.ModuleType(n) for n in ('memory_only','trellis2','trellis2.modules','trellis2.modules.sparse','trellis2.modules.attention')};mods['memory_only'].final_shape_decode=contextlib.nullcontext;mods['trellis2.modules.sparse'].SparseTensor=lambda f,c:types.SimpleNamespace(feats=f,coords=c);mods['trellis2.modules.sparse'].config=types.SimpleNamespace(ATTN='flash_attn');mods['trellis2.modules.attention'].config=types.SimpleNamespace(BACKEND='flash_attn');mods['torch']=types.SimpleNamespace(no_grad=contextlib.nullcontext,random=types.SimpleNamespace(fork_rng=lambda **kw:contextlib.nullcontext()),cuda=types.SimpleNamespace(current_device=lambda:0,empty_cache=lambda:None),manual_seed=lambda _:None,from_numpy=Array,get_default_dtype=lambda:'float32',float32='float32')
        variants={k:(np.zeros((1,4),np.int32),np.full((1,32),i,np.float32)) for i,k in enumerate(t.VARIANTS)};calls=[]
        def decode(z,r):
            self.assertEqual(r,1536);i=int(z.feats.a[0,0]);calls.append(i);return [types.SimpleNamespace(vertices=v+(1 if i==1 and fail else 0),faces=f)],None
        p=types.SimpleNamespace(low_vram=True,device='cpu',decode_shape_slat=decode);engine=types.SimpleNamespace(_pipeline=p,low_vram=True,model_id='microsoft/TRELLIS.2-4B');monitor=types.SimpleNamespace(mark=lambda _:None)
        with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,mods),patch.object(t,'deps',return_value=types.SimpleNamespace(runtime_provenance=lambda:runtime)),patch.object(t.prior.prior.old,'host',side_effect=lambda a:np.asarray(a),create=True),patch.object(t.prior.prior.old,'native_hash',side_effect=t.asha,create=True):
            trace=types.SimpleNamespace(arrays=lambda n,**a:np.savez_compressed(Path(d)/n,**a));fail=True
            with self.assertRaisesRegex(ValueError,'Historical raw replay mismatch'):t.gpu_experiment(engine,m,variants,trace,monitor)
            self.assertEqual(calls,[0,1]);self.assertEqual(list(Path(d).iterdir()),[]);calls.clear();fail=False
            r=t.gpu_experiment(engine,m,variants,trace,monitor);self.assertEqual(calls,list(range(5)));self.assertTrue(r['baseline_exact'] and r['full_correction_exact']);self.assertEqual(len(list(Path(d).iterdir())),6)
    def test_staging(self):
        from tools import cavity_test161 as cli
        p=os.getenv('SPATIALA_TEST161_BUNDLE')
        if not p:self.skipTest('Set SPATIALA_TEST161_BUNDLE')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);calls=[];receipt=out/'job-receipt.json'
            def put(**kw):
                r=json.loads(receipt.read_text());self.assertEqual(r['state'],'STAGING');self.assertEqual(kw['Key'],'queue-jobs/'+r['client_job_id']+'/latent-input.zip');self.assertEqual(t.sha(kw['Body'].read()),t.BUNDLE_SHA);calls.append('put')
            def api(method,route,**kw):
                self.assertEqual(json.loads(receipt.read_text())['state'],'SUBMISSION_UNKNOWN');self.assertEqual((method,route),('POST','run'));calls.append('post');return {'id':'fixture-id','status':'IN_QUEUE'}
            volume=types.SimpleNamespace(bucket='fixture',client=types.SimpleNamespace(put_object=put,head_object=lambda **kw:{'ContentLength':t.BUNDLE_BYTES}));client=types.SimpleNamespace(settings=types.SimpleNamespace(endpoint_id='4isntrues2dcjp'),volume=volume,_api=api)
            with patch.object(cli,'OUT',out),patch.object(t,'identity',return_value='a'*64):
                r=cli.submit(client,'c'*40,Path(p));self.assertEqual(r['queue_id'],'fixture-id');self.assertEqual(calls,['put','post'])
                with self.assertRaisesRegex(ValueError,'Receipt exists'):cli.submit(client,'c'*40,Path(p))
                self.assertEqual(calls,['put','post'])
if __name__=='__main__':unittest.main()
