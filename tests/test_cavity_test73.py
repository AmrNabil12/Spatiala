"""CPU verification of native mesh capture, chunk transfer and reconstruction."""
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
import zipfile
import numpy as np
import torch
from runpod import cavity_test73 as t


class DiskTrace:
    def __init__(self,folder): self.folder=Path(folder); self.index={}
    def save(self,name,data):
        (self.folder/name).write_bytes(data)
        self.index[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    def arrays(self,name,**arrays):
        b=io.BytesIO(); np.savez_compressed(b,**arrays); self.save(name,b.getvalue())


def fixture(folder, meshes, limit):
    trace=DiskTrace(folder); rows=[]
    for label,(v,f) in meshes.items():
        rows.append(dict(stage=label+'_raw',vertices=len(v),faces=len(f),raw_mesh=t.capture_mesh(trace,label,v,f)))
    memory={'observed_within_budget':True}
    manifest=dict(diagnostic=t.MODE,status='diagnostic_completed',complete=True,outcome='paired_raw_mesh_capture_completed',
        source_job_id=t.JOB,source_index_sha256=t.INDEX_SHA,guide_job_id=t.GUIDE_JOB,guide_index_sha256=t.GUIDE_INDEX,
        job_id='examplejob',attempt_id='exampleattempt',revision='rev',request_fingerprint='fp',device_memory=memory)
    report={**manifest,'proposal_spec':t.SPEC,'stages':rows}
    trace.save('report.json',json.dumps(report).encode())
    data=json.dumps(trace.index).encode(); (folder/'index.json').write_bytes(data)
    manifest['index_sha256']=hashlib.sha256(data).hexdigest()
    (folder/'diagnostic-manifest.json').write_text(json.dumps(manifest))
    (folder/'device-memory.json').write_text(json.dumps(memory))
    receipt=folder/'job-receipt.json';receipt.write_text(json.dumps({**manifest,'client_job_id':manifest['job_id']}))
    return t.package_parts(folder,receipt,folder,manifest['attempt_id'],limit=limit)


class Tests(unittest.TestCase):
    def test_native_roundtrip_and_split(self):
        rng=np.random.default_rng(42)
        v=rng.normal(size=(10000,3)).astype(np.float32); v[0,0]=-0.
        f=rng.integers(len(v),size=(12000,3),dtype=np.int32)
        meshes={'baseline':(v,f),'full_guidance':(v[::-1].copy(),f[::-1].copy())}
        counts={k:(len(a),len(b)) for k,(a,b) in meshes.items()}
        with tempfile.TemporaryDirectory() as d,patch.object(t,'CHUNK_ROWS',2000),patch.object(t,'COUNTS',counts):
            root=Path(d); parts=fixture(root,meshes,limit=1024**2+180000)
            self.assertGreater(len(parts),1)
            self.assertTrue(all(p.stat().st_size<=1024**2+180000 for p in parts))
            with self.assertRaisesRegex(ValueError,'Incomplete archive set'):
                t.reconstruct(parts[:-1],root/'missing')
            self.assertFalse((root/'missing').exists())
            with self.assertRaisesRegex(ValueError,'Unexpected, duplicate'):
                t.reconstruct(parts+[parts[0]],root/'duplicate')
            t.reconstruct(list(reversed(parts)),root/'result')
            for k,(a,b) in meshes.items():
                for name,expected in [('vertices',a),('faces',b)]:
                    stored=np.load(root/'result'/f'{k}-{name}.npy',mmap_mode='r',allow_pickle=False)
                    self.assertEqual(stored.dtype,expected.dtype)
                    self.assertEqual(t.array_sha(stored),t.array_sha(expected))
                    del stored
            self.assertTrue((root/'result'/'VERIFIED').exists())

    def test_invalid_native_geometry(self):
        v=np.zeros((3,3),np.float32); f=np.array([[0,1,2]],np.int32)
        with tempfile.TemporaryDirectory() as d:
            trace=DiskTrace(d)
            for a,b in [(v.astype(np.float64),f),(v,f.astype(np.int64)),(v,np.array([[0,1,3]],np.int32)),(v,np.array([[0,1,-1]],np.int32)),(np.full((3,3),np.nan,np.float32),f)]:
                with self.assertRaises(ValueError): t.capture_mesh(trace,'baseline',a,b)

    def test_download_bounded_and_resumable(self):
        payload=b'0123456789'*300000; digest=hashlib.sha256(payload).hexdigest(); calls=[]
        def get_object(**kw): calls.append(kw); return {'Body':io.BytesIO(payload)}
        s3=types.SimpleNamespace(get_object=get_object)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.npz'
            t.download_checked(s3,'bucket','key',p,len(payload),digest,len(payload))
            self.assertEqual(p.read_bytes(),payload)
            t.download_checked(s3,'bucket','key',p,len(payload),digest,len(payload))
            self.assertEqual(len(calls),1)
            p.write_bytes(b'bad')
            with self.assertRaises(ValueError): t.download_checked(s3,'bucket','key',p,len(payload)-1,digest)
            self.assertEqual(p.read_bytes(),b'bad'); self.assertFalse(p.with_name(p.name+'.part').exists())
            with self.assertRaises(ValueError): t.download_checked(s3,'bucket','key',p,len(payload),'0'*64)
            self.assertEqual(p.read_bytes(),b'bad')
            t.download_checked(s3,'bucket','key',p,len(payload),digest,len(payload));self.assertEqual(p.read_bytes(),payload)

    def test_bad_index(self):
        for name,size in [('../a.npz',1),('index.json',1),('data.npz',33*1024**2)]:
            with self.assertRaises(ValueError): t.check_index({'report.json':dict(bytes=1,sha256='0'*64),name:dict(bytes=size,sha256='0'*64)})

    def test_tampered_archive(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32);f=np.array([[0,1,2]],np.int32)
        meshes={k:(v,f) for k in t.VARIANTS}
        with tempfile.TemporaryDirectory() as d,patch.object(t,'COUNTS',{k:(3,1) for k in t.VARIANTS}):
            root=Path(d);parts=fixture(root,meshes,limit=t.PART_LIMIT)
            self.assertEqual(len(parts),1)
            out=root/'bad.zip'
            with zipfile.ZipFile(parts[0]) as z,zipfile.ZipFile(out,'w') as w:
                for name in z.namelist():
                    data=z.read(name)
                    if name=='baseline-vertices-000.npz': data=bytes([data[0]^1])+data[1:]
                    w.writestr(name,data)
            with self.assertRaisesRegex(ValueError,'Artifact checksum mismatch'): t.reconstruct([out],root/'bad')
            self.assertFalse((root/'bad').exists())

    def run_mock(self, fail=False):
        c=np.array([[0,x,y,z] for x in range(40,44) for y in range(40,44) for z in range(40,44)],np.int32)
        a=np.zeros((len(c),2),np.float32);b=np.ones_like(a)
        seen=[]; rows=[]; files={}; state={'variant':0}
        v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32); f=np.array([[0,1,2]],np.int32)
        class Sparse:
            def __init__(self,feats,coords):self.feats,self.coords=feats,coords
        class Trace:
            def __init__(self):self.rows=rows;self.identity={};self.raster=self
            def arrays(self,n,**arr):files[n]=arr
            def layers(self,vs,fs,views,**kw):
                for mat,w,h,_,_ in views:
                    d=np.full((h,w),state['variant']*.005,np.float32)
                    yield d,d+.005,None,None,None
        trace=Trace()
        def decode(z,r):
            state['variant']=len(seen);seen.append(z.feats.numpy().copy());return [types.SimpleNamespace(vertices=torch.from_numpy(v.copy()),faces=torch.from_numpy(f.copy()))],None
        engine=types.SimpleNamespace(low_vram=True,gpu_name='mock Ada',_pipeline=types.SimpleNamespace(device='cpu',decode_shape_slat=decode))
        def stage(name):return {'packages':{},'sources':{},'cached_revisions':{}} if name=='environment' else {'vertices':3,'faces':1}
        hist=(np.column_stack([np.eye(3),np.zeros(3)]),2,2,0,1)
        ref=types.SimpleNamespace(stage=stage,config=types.SimpleNamespace(views=[types.SimpleNamespace(name='rear')],thresholds=[.004]))
        def raw(name,view):
            d=np.full((2,2),3. if fail else (0 if name=='baseline' else .005),np.float32);return d,d+.005
        guide=types.SimpleNamespace(base={'coords':c,'feats':a},guide={'coords':c,'feats':b},stage=stage,raw=raw)
        deps=types.SimpleNamespace(exact=lambda a,b:{'exact':bool(np.array_equal(a,b) and a.dtype==b.dtype)},runtime_provenance=lambda:{'packages':{},'sources':{}},windows=lambda cfg:[hist],region_metrics=lambda *a:{},compare_regions=lambda *a:{},depth_comparison=lambda a,b:{},parity=lambda *a:{'exact':True})
        modules={n:types.ModuleType(n) for n in ('trellis2','trellis2.modules','trellis2.modules.sparse','memory_only')};modules['trellis2.modules.sparse'].SparseTensor=Sparse;modules['memory_only'].final_shape_decode=contextlib.nullcontext
        fork=torch.random.fork_rng
        with patch.object(t,'dependencies',return_value=deps),patch.object(t,'COUNTS',{k:(3,1) for k in t.VARIANTS}),patch.dict(sys.modules,modules),patch.object(torch.cuda,'current_device',return_value=0),patch.object(torch.cuda,'empty_cache'),patch.object(torch.random,'fork_rng',side_effect=lambda *a,**kw:fork(devices=[])):
            if fail:
                with self.assertRaises(t.BaselineMismatch): t.gpu_experiment(engine,ref,guide,trace,types.SimpleNamespace(mark=lambda _:None))
                self.assertEqual(len(seen),1);self.assertFalse(any('-vertices-' in n for n in files));return
            self.assertEqual(t.gpu_experiment(engine,ref,guide,trace,types.SimpleNamespace(mark=lambda _:None)),'paired_raw_mesh_capture_completed')
        self.assertEqual(len(seen),2);self.assertEqual([r['stage'] for r in rows],t.STAGES)
        self.assertTrue(np.array_equal(seen[0],a));self.assertTrue(np.array_equal(seen[1],b))
        for label in t.VARIANTS:
            self.assertEqual(t.array_sha(files[label+'-vertices-000.npz']['data']),t.array_sha(v))
            self.assertEqual(t.array_sha(files[label+'-faces-000.npz']['data']),t.array_sha(f))

    def test_mock_decode_only(self): self.run_mock()
    def test_mock_baseline_gate(self): self.run_mock(True)

if __name__=='__main__':unittest.main()
