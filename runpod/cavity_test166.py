"""Pinned DINOv3-only diagnostic. No TRELLIS engine, diffusion, or repair."""
from __future__ import annotations
import gc
import hashlib
import json
import math
import os
import re
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
if __package__:
    from . import cavity_test114 as prior, encoder150 as encoder
else:
    import cavity_test114 as prior
    import encoder150 as encoder

MODE='cavity-encoder-only-test166'
FLAGS=dict(prior.FLAGS,SPATIALA_CAVITY_TEST87='0',SPATIALA_CAVITY_TEST114='0',SPATIALA_CAVITY_TEST144='0',SPATIALA_CAVITY_TEST150='0',SPATIALA_CAVITY_TEST156='0',SPATIALA_CAVITY_TEST161='0',SPATIALA_CAVITY_TEST166='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
BUNDLE_SHA='457781b5c82db1681fd86000c83d081c853a00509619fe30602426b86f8b03ab'
BUNDLE_BYTES=81017743
MANIFEST_SHA='b6ed412c31470e49c412846776e28073fcb9812291052bdc1eca09692118b752'
CASE_NAMES=('blind-nominal-local', 'blind-xminus-local', 'blind-xplus-local', 'through-nominal-analytic', 'through-xminus-analytic', 'through-xplus-analytic')
CHECKPOINT_FILES={'config.json': {'bytes': 745, 'sha256': '135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5'}, 'model.safetensors': {'bytes': 1212559808, 'sha256': 'dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179'}}
OUTPUT_BUDGET=32*1024**2
HEADROOM=2*1024**3
MODEL='facebook/dinov3-vitl16-pretrain-lvd1689m'
REVISION='ea8dc2863c51be0a264bab82070e3e8836b02d51'
SPEC=dict(encoder=MODEL,checkpoint_revision=REVISION,transformers='4.57.6',torch='2.7.1+cu128',offline=True,seed=42,history=5,cases=6,hypotheses=99,manifest_sha256=MANIFEST_SHA,diffusion=False,production_authorization=False)
require=prior.require

def identity():
    return prior.prior.dependencies().fingerprint(BUNDLE_SHA,dict(diagnostic=MODE,spec=SPEC))

def validate_request(body,schema):
    require(isinstance(body,dict) and set(body)=={'schema_version','diagnostic','client_job_id','input_sha256'} and type(body['schema_version']) is int and body['schema_version']==schema and body['diagnostic']==MODE and body['input_sha256']==BUNDLE_SHA and isinstance(body['client_job_id'],str) and re.fullmatch('[0-9a-f]{32}',body['client_job_id']),'Invalid Test 166 request')

def verify_bundle(bundle):
    bundle=Path(bundle)
    require(bundle.is_file() and bundle.stat().st_size==BUNDLE_BYTES and encoder.sha(bundle)==BUNDLE_SHA,'Test 166 bundle bytes/checksum mismatch')


def extract_bundle(bundle,dest):
    """Only copy pinned data. Never execute archive Python or extract arbitrary paths."""
    verify_bundle(bundle);dest=Path(dest)
    with zipfile.ZipFile(bundle) as z:
        names=z.namelist();require(len(names)==len(set(names)),'Duplicate ZIP member')
        raw=z.read('manifest.json');require(len(raw)<=128*1024 and hashlib.sha256(raw).hexdigest()==MANIFEST_SHA,'Input manifest mismatch')
        m=json.loads(raw);require(m['model']==MODEL and m['revision']==REVISION and m['transformers']==SPEC['transformers'] and len(m['historical'])==5 and tuple(c['name'] for c in m['cases'])==CASE_NAMES and all(len(c['candidates'])==(15 if c['name'].endswith('-local') else 18) for c in m['cases']) and len(m['files'])==121,'Unexpected manifest layout')
        require(set(m['files'])=={h[k] for h in m['historical'] for k in ('image','reference')} | {c[k] for c in m['cases'] for k in ('target_image','roi')} | {h['image'] for c in m['cases'] for h in c['candidates']},'Manifest references mismatch')
        total=0
        for name,digest in m['files'].items():
            p=PurePosixPath(name)
            require(p.parts[0]=='inputs' and not p.is_absolute() and '..' not in p.parts and '\\' not in name and p.suffix in ('.png','.npy','.npz'),'Unsafe input name')
            item=z.getinfo(name);total+=item.file_size
            require(0<item.file_size<=32*1024**2 and total<=96*1024**2,'Unpacked input exceeds budget')
            path=dest.joinpath(*p.parts);path.parent.mkdir(parents=True,exist_ok=True)
            data=z.read(item);require(hashlib.sha256(data).hexdigest()==digest,'Input checksum mismatch: '+name)
            with path.open('xb') as f:f.write(data)
        (dest/'manifest.json').write_bytes(raw)
    return m


def validate_report(report,manifest):
    require(report['input_manifest_sha256']==MANIFEST_SHA and report['protocol']==manifest['protocol'],'Encoder report input mismatch')
    require(report['state'] in ('ABSTAIN_REPLAY_MISMATCH','COMPLETED_DIAGNOSTIC_ONLY'),'Unexpected encoder outcome')
    require(report['model']==MODEL and report['revision']==REVISION and report['transformers_version']==SPEC['transformers'] and report['torch_version']==SPEC['torch'] and report['device']=='cuda','Encoder runtime mismatch')
    require(report['checkpoint_files']==CHECKPOINT_FILES,'Checkpoint bytes mismatch')
    require(isinstance(report.get('gpu'),str) and '6000 ada' in report['gpu'].lower(),'Encoder GPU mismatch')
    require(set(report['parity'])=={h['name'] for h in manifest['historical']},'Incomplete historical replay')
    for r in report['parity'].values():
        require(all(math.isfinite(r[k]) and r[k]>=0 for k in ('global_rms','max_token_rms','p95_token_rms','max_abs')) and type(r['passed']) is bool and r['passed']==(r['global_rms']<=.002 and r['max_token_rms']<=.02),'Invalid replay metrics')
    all_pass=all(r['passed'] for r in report['parity'].values())
    require((report['state']=='COMPLETED_DIAGNOSTIC_ONLY')==all_pass,'Replay decision mismatch')
    require(set(report['scores'])==({c['name'] for c in manifest['cases']} if all_pass else set()),'Hypothesis scoring before replay pass or incomplete scores')
    return all_pass


def encoder_experiment(bundle,trace,monitor):
    import torch
    require(str(torch.__version__)==SPEC['torch'],'Unexpected PyTorch version')
    require(Path(os.environ.get('HF_HOME','/missing')).resolve()==Path('/runpod-volume/hf_cache'),'Expected historical HF_HOME')
    require(os.getenv('HF_HUB_CACHE') in (None,'/runpod-volume/hf_cache/hub'),'Unexpected HF_HUB_CACHE')
    with tempfile.TemporaryDirectory(prefix='spatiala-test166-') as tmp:
        root=Path(tmp);m=extract_bundle(bundle,root);out=root/'results-166'
        old_root=encoder.ROOT
        try:
            encoder.ROOT=root
            monitor.mark('dino_encoder_only')
            encoder.main(['--offline','--cache-dir','/runpod-volume/hf_cache/hub','--device','cuda','--out',str(out)])
        finally:
            encoder.ROOT=old_root
            gc.collect();torch.cuda.empty_cache()
        report=json.loads((out/'report.json').read_text());passed=validate_report(report,m)
        if passed:
            for case in m['cases']:
                name=case['name']+'-distances.npz';path=out/name
                require(path.is_file() and 0<path.stat().st_size<=4*1024**2,'Missing or oversized score maps')
                trace.save(name,path.read_bytes())
        trace.save('input-manifest.json',(root/'manifest.json').read_bytes())
        return report


def run(worker,event,body):
    t3=prior.prior.dependencies();validate_request(body,t3.SCHEMA_VERSION)
    require(all(os.getenv(k)==v for k,v in FLAGS.items()),'Test 166 endpoint flags mismatch')
    require(os.getenv('SPATIALA_VOLUME_QUOTA_BYTES')=='24000000000','Unexpected volume quota')
    revision=os.getenv('SPATIALA_REVISION','unknown');require(re.fullmatch('[0-9a-f]{40}',revision) and os.getenv('commit_id')==revision,'Deployment revision mismatch')
    job=t3.identifier(body['client_job_id']);fp=identity()
    with worker.lock:
        store=worker.store or t3.ArtifactStore(quota_bytes=int(os.environ['SPATIALA_VOLUME_QUOTA_BYTES']));root=store.job(job);dest=root/'diagnostic-manifest.json'
        if dest.exists():
            m=t3.read(dest);require(m['request_fingerprint']==fp and m['diagnostic']==MODE and m['revision']==revision,'Existing diagnostic differs');return m
        require(worker.engine is None,'Encoder job requires a fresh diagnostic worker without a TRELLIS engine')
        bundle=root/'encoder-input.zip';verify_bundle(bundle);store.headroom(minimum=HEADROOM+OUTPUT_BUDGET)
        with store.claim(job,fp,event.get('id')) as (attempt,directory):
            started=time.monotonic();trace=None
            common=dict(job_id=job,attempt_id=attempt,input_sha256=BUNDLE_SHA,request_fingerprint=fp,diagnostic=MODE,revision=revision,spec=SPEC)
            stage='gpu_policy'
            try:
                import torch
                policy=t3.validate_cuda(torch,'1536_cascade')
                require('6000 ada' in policy['name'].lower() and policy['tier']==48 and
                        policy['budget_bytes']==min(48000000000,policy['total_bytes']-512*1024**2) and
                        0<policy['budget_bytes']<=48000000000,'RTX 6000 Ada 48 GB tier and safe memory budget required')
                print('Test 166 GPU policy:',policy,flush=True)
                stage='memory_monitor'
                monitor=t3.DeviceMemory(directory/'device-memory.json',torch.cuda,budget_bytes=policy['budget_bytes'])
                with monitor:
                    stage='encoder_experiment'
                    trace=prior.old.Evidence(directory/'cavity-test166');trace.remaining=OUTPUT_BUDGET+1024**2;evidence=encoder_experiment(bundle,trace,monitor)
                stage='finalize_evidence'
                require(monitor.report['observed_within_budget'],'Observed GPU memory exceeds budget')
                common.update(complete=True,outcome=evidence['state'])
                index_sha=trace.finish(dict(common,state=evidence['state'],encoder_report=evidence));store.headroom()
                result=dict(common,schema_version=t3.SCHEMA_VERSION,status='diagnostic_completed',profile_prefix=trace.directory.relative_to(store.root).as_posix()+'/',index_sha256=index_sha,seconds=time.monotonic()-started,device_memory=monitor.report)
                t3.publish_json(dest,result);return result
            except Exception as error:
                # Record exception class only: never serialize auth/cache exception bodies.
                t3.publish_json(root/'status.json',dict(status='FAILED',job_id=job,attempt_id=attempt,request_fingerprint=fp,stage=stage,error=type(error).__name__))
                raise RuntimeError('Test 166 failed at '+stage+': '+type(error).__name__) from None
