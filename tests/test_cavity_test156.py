"""CPU protocol tests. Real DINO and RunPod execution are not exercised."""
import contextlib
import hashlib
import json
import os
import tempfile
import threading
import types
import sys
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from runpod import cavity_test156 as t

class Test156(unittest.TestCase):
    def manifest(self):
        return {'protocol':{},'historical':[{'name':str(i)} for i in range(5)],'cases':[{'name':name} for name in t.CASE_NAMES]}

    def report(self,passed=True):
        m=self.manifest();row=dict(passed=True,global_rms=.001,max_token_rms=.01,p95_token_rms=.002,max_abs=.05,exact=False)
        r=dict(input_manifest_sha256=t.MANIFEST_SHA,protocol=m['protocol'],state='COMPLETED_DIAGNOSTIC_ONLY',model=t.MODEL,revision=t.REVISION,transformers_version=t.SPEC['transformers'],torch_version=t.SPEC['torch'],device='cuda',gpu='NVIDIA RTX 6000 Ada Generation',parity={h['name']:dict(row) for h in m['historical']},scores={name:{} for name in t.CASE_NAMES},checkpoint_files=t.CHECKPOINT_FILES)
        if not passed:r.update(state='ABSTAIN_REPLAY_MISMATCH',scores={});r['parity']['0'].update(passed=False,global_rms=.003)
        return r

    def test_request_pinned(self):
        body=dict(schema_version=1,diagnostic=t.MODE,client_job_id='a'*32,input_sha256=t.BUNDLE_SHA)
        t.validate_request(body,1)
        for extra in ({'schema_version':True},{'diagnostic':'production'},{'client_job_id':'../escape'},{'input_sha256':'0'*64},{'model':'arbitrary'}):
            with self.assertRaises(ValueError):t.validate_request(dict(body,**extra),1)

    def test_bundle_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.zip';p.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):t.verify_bundle(p)
            with patch.object(t,'BUNDLE_BYTES',5):
                with self.assertRaises(ValueError):t.verify_bundle(p)

    def test_manifest_paths(self):
        # Construct a manifest with valid pinned hashes under patched constants;
        # independently exercise the extraction path guard rather than hash rejection.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'data.zip';bundle=os.environ.get('SPATIALA_TEST156_BUNDLE')
            if not bundle:self.skipTest('Set SPATIALA_TEST156_BUNDLE')
            with zipfile.ZipFile(bundle) as z:m=json.loads(z.read('manifest.json'))
            old=m['historical'][0]['image'];new='inputs/../outside.png';m['historical'][0]['image']=new;m['files'][new]=m['files'].pop(old)
            raw=json.dumps(m).encode()
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('manifest.json',raw)
                for n in m['files']:z.writestr(n,b'x')
            # Pin the small fixture and its file digests; first unsafe name must fail before any copy.
            m['files']={n:hashlib.sha256(b'x').hexdigest() for n in m['files']};raw=json.dumps(m).encode();p.unlink()
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('manifest.json',raw)
                for n in m['files']:z.writestr(n,b'x')
            with patch.object(t,'BUNDLE_BYTES',p.stat().st_size),patch.object(t,'BUNDLE_SHA',t.encoder.sha(p)),patch.object(t,'MANIFEST_SHA',hashlib.sha256(raw).hexdigest()):
                with self.assertRaisesRegex(ValueError,'Unsafe input name'):t.extract_bundle(p,root/'out')
            self.assertFalse((root/'out'/'outside.png').exists())

    def test_report_success(self):self.assertTrue(t.validate_report(self.report(),self.manifest()))
    def test_report_abstention(self):self.assertFalse(t.validate_report(self.report(False),self.manifest()))
    def test_report_gate_blocks_scores(self):
        r=self.report(False);r['scores'][t.CASE_NAMES[0]]={}
        with self.assertRaisesRegex(ValueError,'scoring before replay'):t.validate_report(r,self.manifest())
    def test_report_false_pass(self):
        r=self.report();r['parity']['0']['global_rms']=.003
        with self.assertRaisesRegex(ValueError,'Invalid replay metrics'):t.validate_report(r,self.manifest())
    def test_report_incomplete_replay(self):
        r=self.report();del r['parity']['0']
        with self.assertRaisesRegex(ValueError,'Incomplete historical'):t.validate_report(r,self.manifest())
    def test_report_wrong_runtime(self):
        for key in ('model','revision','torch_version','gpu'):
            r=self.report();r[key]='wrong'
            with self.assertRaises(ValueError):t.validate_report(r,self.manifest())
    def test_real_bundle_optional(self):
        path=os.environ.get('SPATIALA_TEST156_BUNDLE')
        if not path:self.skipTest('Set SPATIALA_TEST156_BUNDLE to verify actual downloaded bundle')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m=t.extract_bundle(Path(path),root)
            self.assertEqual(len(m['files']),157)
            for h in m['historical']:
                with np.load(root/h['reference'],allow_pickle=False) as a:
                    self.assertEqual(a['cond'].shape,t.encoder.SHAPE);self.assertEqual(a['cond'].dtype,np.float32);self.assertTrue(np.isfinite(a['cond']).all());self.assertEqual(np.count_nonzero(a['neg_cond']),0)
            self.assertFalse((root/'run156.py').exists())
    def mock_worker(self,passed,total_bytes=50867404800):
        path=os.environ.get('SPATIALA_TEST156_BUNDLE')
        if not path:self.skipTest('Set SPATIALA_TEST156_BUNDLE to exercise real staging data')
        job='a'*32;attempt='b'*32;revision='c'*40;fp='d'*64
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);jobroot=root/'queue-jobs'/job;jobroot.mkdir(parents=True)
            # Pin the complete source bundle; the mock worker copies no executable from it.
            import shutil
            shutil.copyfile(path,jobroot/'encoder-input.zip')
            class Store:
                def __init__(self):self.root=root
                def job(self,j):return root/'queue-jobs'/j
                def headroom(self,**kwargs):pass
                @contextlib.contextmanager
                def claim(self,*args):
                    p=jobroot/'attempts'/attempt;p.mkdir(parents=True);yield attempt,p
            budget=min(48000000000,total_bytes-512*1024**2)
            class Monitor:
                def __init__(self,path,*args,**kwargs):
                    if kwargs['budget_bytes']!=budget:raise AssertionError('Incorrect monitor budget')
                    self.path=path;self.report={'observed_within_budget':True,'budget_bytes':budget}
                def mark(self,stage):pass
                def __enter__(self):return self
                def __exit__(self,*args):self.path.write_text(json.dumps(self.report))
            dep=types.SimpleNamespace(SCHEMA_VERSION=1,identifier=lambda s:s,fingerprint=lambda *a:fp,read=lambda p:json.loads(p.read_text()),publish_json=lambda p,m:p.write_text(json.dumps(m)),validate_cuda=lambda *a:dict(name='RTX 6000 Ada Generation',tier=48,total_bytes=total_bytes,budget_bytes=budget),DeviceMemory=Monitor)
            fake_torch=types.SimpleNamespace(__version__=t.SPEC['torch'],cuda=types.SimpleNamespace(empty_cache=lambda:None))
            worker=types.SimpleNamespace(store=Store(),engine=None,lock=threading.Lock())
            body=dict(schema_version=1,diagnostic=t.MODE,client_job_id=job,input_sha256=t.BUNDLE_SHA)
            def fake_main(argv):
                self.assertIn('--offline',argv);self.assertEqual(argv[argv.index('--cache-dir')+1],'/runpod-volume/hf_cache/hub');self.assertFalse((t.encoder.ROOT/'run156.py').exists())
                out=Path(argv[argv.index('--out')+1]);out.mkdir();m=json.loads((t.encoder.ROOT/'manifest.json').read_text());r=self.report(passed);r['protocol']=m['protocol'];r['parity']={h['name']:row for h,row in zip(m['historical'],r['parity'].values())};(out/'report.json').write_text(json.dumps(r))
                if passed:
                    for c in m['cases']:np.savez_compressed(out/(c['name']+'-distances.npz'),roi=np.ones((64,64),np.float32))
            env=dict(t.FLAGS,HF_HOME='/runpod-volume/hf_cache',SPATIALA_VOLUME_QUOTA_BYTES='24000000000',SPATIALA_REVISION=revision,commit_id=revision)
            with patch.dict(os.environ,env,clear=True),patch.dict(sys.modules,{'torch':fake_torch}),patch.object(t.prior.prior,'dependencies',return_value=dep),patch.object(t.encoder,'main',side_effect=fake_main) as enc:
                result=t.run(worker,{'id':'queue-id'},body);self.assertEqual(enc.call_count,1)
                self.assertEqual(t.run(worker,{'id':'queue-id'},body),result);self.assertEqual(enc.call_count,1)
            profile=root/result['profile_prefix'];r=json.loads((profile/'report.json').read_text());idx=json.loads((profile/'index.json').read_text())
            self.assertEqual(r['revision'],revision);self.assertEqual(r['encoder_report']['revision'],t.REVISION);self.assertEqual(result['outcome'],r['encoder_report']['state']);self.assertEqual(set(idx),{'report.json','input-manifest.json'}|({name+'-distances.npz' for name in t.CASE_NAMES} if passed else set()))
            for name,row in idx.items():self.assertEqual(t.encoder.sha(profile/name),row['sha256'])
            self.assertIsNone(worker.engine)
    def test_mock_worker_success(self):self.mock_worker(True)
    def test_mock_worker_reduced_budget(self):self.mock_worker(True,47667740672)
    def test_mock_worker_replay_abstention(self):self.mock_worker(False)

    def test_zero_baseline_not_improvement(self):
        candidates=[dict(id='none',warp=0,floor_fraction=None),dict(id='floor',warp=0,floor_fraction=.65)]
        r=t.encoder.foldscores({'rgb':np.zeros((2,64,64),np.float32)},np.ones((64,64),np.float32),candidates,'rgb')
        self.assertEqual(r['decision'],'abstain')
        self.assertTrue(all(f['gain']==0 for f in r['folds']))

    def test_large_staging_preserves_receipt(self):
        from tools import cavity_test156 as cli
        path=os.environ.get('SPATIALA_TEST156_BUNDLE')
        if not path:self.skipTest('Set SPATIALA_TEST156_BUNDLE')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);receipt_path=out/'job-receipt.json';calls=[]
            def put_object(**kw):
                self.assertEqual(kw['Bucket'],'fixture');r=json.loads(receipt_path.read_text())
                self.assertEqual(r['state'],'STAGING');self.assertEqual(kw['Key'],'queue-jobs/'+r['client_job_id']+'/encoder-input.zip')
                h=hashlib.sha256();size=0
                for block in iter(lambda:kw['Body'].read(1024**2),b''):size+=len(block);h.update(block)
                self.assertGreater(size,32*1024**2);self.assertEqual(size,t.BUNDLE_BYTES);self.assertEqual(h.hexdigest(),t.BUNDLE_SHA);calls.append('put')
            def head_object(**kw):
                self.assertEqual(calls,['put']);return {'ContentLength':t.BUNDLE_BYTES}
            def api(method,route,**kw):
                r=json.loads(receipt_path.read_text());self.assertEqual(r['state'],'SUBMISSION_UNKNOWN');self.assertEqual((method,route),('POST','run'));self.assertEqual(kw['json']['input']['client_job_id'],r['client_job_id']);calls.append('post');return {'id':'fixture-id','status':'IN_QUEUE'}
            volume=types.SimpleNamespace(bucket='fixture',client=types.SimpleNamespace(put_object=put_object,head_object=head_object))
            client=types.SimpleNamespace(settings=types.SimpleNamespace(endpoint_id='4isntrues2dcjp'),volume=volume,_api=api)
            with patch.object(cli,'OUT',out):
                r=cli.submit(client,'c'*40,Path(path));self.assertEqual(r['queue_id'],'fixture-id');self.assertEqual(calls,['put','post']);self.assertEqual(r,json.loads(receipt_path.read_text()))
                with self.assertRaisesRegex(ValueError,'Receipt exists'):cli.submit(client,'c'*40,Path(path))
                self.assertEqual(calls,['put','post'])
    def test_staging_size_mismatch_never_submits(self):
        from tools import cavity_test156 as cli
        path=os.environ.get('SPATIALA_TEST156_BUNDLE')
        if not path:self.skipTest('Set SPATIALA_TEST156_BUNDLE')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);calls=[]
            volume=types.SimpleNamespace(bucket='fixture',client=types.SimpleNamespace(put_object=lambda **kw:calls.append('put'),head_object=lambda **kw:{'ContentLength':1}))
            client=types.SimpleNamespace(settings=types.SimpleNamespace(endpoint_id='4isntrues2dcjp'),volume=volume,_api=lambda *a,**kw:calls.append('post'))
            with patch.object(cli,'OUT',out):
                with self.assertRaisesRegex(ValueError,'Staged bundle size mismatch'):cli.submit(client,'c'*40,Path(path))
            self.assertEqual(calls,['put']);self.assertEqual(json.loads((out/'job-receipt.json').read_text())['state'],'STAGING')

    def test_score_decision(self):
        candidates=[dict(id='none',warp=0,floor_fraction=None),dict(id='floor',warp=0,floor_fraction=.65)]
        weights=np.ones((64,64),np.float32);base=np.ones((64,64),np.float32);floor=.8*base
        maps={'rgb':np.stack([base,floor])}
        r=t.encoder.foldscores(maps,weights,candidates,'rgb');self.assertEqual(r['decision'],'floor_favored_exploratory')
        maps['rgb'][1,0:32]=1.2
        r=t.encoder.foldscores(maps,weights,candidates,'rgb');self.assertEqual(r['decision'],'abstain')

if __name__=='__main__':unittest.main()
