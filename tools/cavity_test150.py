"""Single pinned Test 150 queue job with verified staging and resumable download."""
import argparse
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
import httpx
from tools import cavity_test1 as t1
from tools import cavity_test3 as old
from tools.cavity_test87 import endpoint_id
from pipeline.job_protocol import SCHEMA_VERSION,identifier
from pipeline.runpod_queue_client import save_receipt
from runpod import cavity_test150 as t
from runpod.cavity_test73 import check_index,download_checked,package_parts
OUT=t1.ROOT/'output/cavity-test150'
DEFAULT=Path.home()/'Downloads'/'Spatiala-Test150-encoder.zip'
require=t.require

def preflight(bundle):
    def git(*args):return subprocess.check_output(['git',*args],cwd=t1.ROOT,text=True).strip()
    revision=git('rev-parse','HEAD');require(git('branch','--show-current')=='diagnose/cavity-preservation' and git('rev-parse','origin/diagnose/cavity-preservation')==revision and not git('status','--porcelain','--untracked-files=no'),'Expected clean pushed diagnostic branch')
    require(not (OUT/'job-receipt.json').exists(),'Receipt exists; resume, never submit twice');t.verify_bundle(bundle)
    endpoint=endpoint_id();require(endpoint=='4isntrues2dcjp' and os.getenv('RUNPOD_API_KEY'),'Expected isolated endpoint and RUNPOD_API_KEY')
    with httpx.Client(headers={'Authorization':'Bearer '+os.environ['RUNPOD_API_KEY']},timeout=30) as api:actual=api.get(t1.API+'/'+endpoint).raise_for_status().json()
    env=actual['env'];require(actual['id']==endpoint and actual['image']==t1.IMAGE+revision and env.get('commit_id')==revision,'Diagnostic image or commit_id mismatch')
    bad=[k for k,v in t.FLAGS.items() if env.get(k)!=v];require(not bad,'Endpoint flag mismatch: '+', '.join(bad))
    require(env.get('SPATIALA_VOLUME_QUOTA_BYTES')=='24000000000' and actual['workers']['min']==0 and actual['workers']['max']==1 and (t1.VOLUME in actual.get('networkVolumes',[]) or any(m['volumeId']==t1.VOLUME for m in actual.get('mounts',{}).get('network',[]))),'Diagnostic scaling, quota or volume mismatch')
    client=old.connection(endpoint);require(client.execution_timeout_ms()==1800000,'Expected 1800-second execution timeout');v=client.volume
    used=sum(int(obj['Size']) for page in v.client.get_paginator('list_objects_v2').paginate(Bucket=v.bucket) for obj in page.get('Contents',[]));free=24000000000-used
    needed=t.HEADROOM+t.BUNDLE_BYTES+t.OUTPUT_BUDGET
    print('Volume used:',used,'bytes; available:',free,'bytes; required:',needed,flush=True)
    require(free>=needed,'Insufficient volume quota; preserve earlier evidence');require(shutil.disk_usage(OUT).free>=2*t.OUTPUT_BUDGET+1024**2,'Insufficient local output disk')
    print('Test 150 preflight passed; no GPU submission',flush=True);return client,revision


def submit(client,revision,bundle):
    t.verify_bundle(bundle)
    path=OUT/'job-receipt.json';require(not path.exists(),'Receipt exists; resume, never submit twice');job=uuid.uuid4().hex;receipt=dict(client_job_id=job,input_sha256=t.BUNDLE_SHA,request_fingerprint=t.identity(),revision=revision,endpoint_id=client.settings.endpoint_id,state='STAGING',diagnostic=t.MODE)
    with path.open('x') as f:json.dump(receipt,f);f.flush();os.fsync(f.fileno())
    key='queue-jobs/'+job+'/encoder-input.zip'
    # Large but exactly pinned diagnostic bundle; leave the standard 32 MiB image guard unchanged.
    print('Staging pinned encoder bundle...',t.BUNDLE_BYTES,'bytes',flush=True)
    with bundle.open('rb') as stream:
        client.volume.client.put_object(Bucket=client.volume.bucket,Key=key,Body=stream)
    require(client.volume.client.head_object(Bucket=client.volume.bucket,Key=key)['ContentLength']==t.BUNDLE_BYTES,'Staged bundle size mismatch')
    receipt['state']='SUBMISSION_UNKNOWN';save_receipt(path,receipt)
    answer=client._api('POST','run',json={'input':dict(schema_version=SCHEMA_VERSION,diagnostic=t.MODE,client_job_id=job,input_sha256=t.BUNDLE_SHA),'policy':{'executionTimeout':1800000,'ttl':86400000}});q=answer['id'];require(isinstance(q,str) and re.fullmatch('[a-zA-Z0-9_-]{1,128}',q),'Invalid queue ID; reconcile, never resubmit');receipt.update(queue_id=q,state=answer.get('status','IN_QUEUE'));save_receipt(path,receipt);return receipt


def fetch(client,receipt):
    job=identifier(receipt['client_job_id']);base='queue-jobs/'+job+'/';require(receipt['diagnostic']==t.MODE and receipt['input_sha256']==t.BUNDLE_SHA and receipt['request_fingerprint']==t.identity(),'Receipt mismatch');state=None;until=time.monotonic()+3600
    while time.monotonic()<until:
        m=client.volume.json(base+'diagnostic-manifest.json')
        if m is not None:break
        status=client.volume.json(base+'status.json')
        if status and status.get('status')=='FAILED':raise RuntimeError('Diagnostic failed: '+str(status.get('error',''))[:1000])
        q=receipt.get('queue_id');require(isinstance(q,str) and re.fullmatch('[a-zA-Z0-9_-]{1,128}',q),'Unknown submission state; reconcile, do not resubmit');answer=client._api('GET','status/'+q);new=answer.get('status')
        if new!=state:print('Test 150',job,new,flush=True);state=new
        if new in ('FAILED','CANCELLED','TIMED_OUT'):raise RuntimeError('Queue terminal state '+new+'; preserve receipt')
        time.sleep(5)
    else:raise TimeoutError('Local polling timeout; resume, not submit')
    attempt=identifier(m['attempt_id']);prefix=base+'attempts/'+attempt+'/cavity-test150/'
    require(m['status']=='diagnostic_completed' and m['complete'] is True and m['outcome'] in ('ABSTAIN_REPLAY_MISMATCH','COMPLETED_DIAGNOSTIC_ONLY') and m['job_id']==job and m['profile_prefix']==prefix and m['spec']==t.SPEC and all(m[k]==receipt[k] for k in ('diagnostic','input_sha256','request_fingerprint','revision')),'Unexpected manifest identity')
    dest=OUT/attempt;dest.mkdir(exist_ok=True)
    def download(n,limit,digest,size=None):download_checked(client.volume.client,client.volume.bucket,prefix+n,dest/n,limit,digest,size)
    download('index.json',1024**2,m['index_sha256']);idx=check_index(t1.read(dest/'index.json'))
    expected={'report.json','input-manifest.json'}|({name+'-distances.npz' for name in t.CASE_NAMES} if m['outcome']=='COMPLETED_DIAGNOSTIC_ONLY' else set())
    require(set(idx)==expected and sum(i['bytes'] for i in idx.values())<=t.OUTPUT_BUDGET,'Unexpected encoder evidence index')
    for name,item in idx.items():download(name,item['bytes'],item['sha256'],item['bytes'])
    report=t1.read(dest/'report.json');require(all(report[k]==m[k] for k in ('job_id','attempt_id','revision','request_fingerprint','input_sha256','diagnostic','spec','complete','outcome')) and report['state']==m['outcome'],'Report identity mismatch')
    require(t.encoder.sha(dest/'input-manifest.json')==t.MANIFEST_SHA,'Input manifest changed');t.validate_report(report['encoder_report'],t1.read(dest/'input-manifest.json'))
    memory=client.volume.json(base+'attempts/'+attempt+'/device-memory.json');require(memory==m['device_memory'] and memory['observed_within_budget'],'Memory report mismatch');save_receipt(dest/'diagnostic-manifest.json',m);save_receipt(dest/'device-memory.json',memory)
    for p in package_parts(dest,OUT/'job-receipt.json',OUT,attempt):
        new=p.with_name(p.name.replace('-test73-','-test150-'));os.replace(p,new);print('Evidence archive:',new,'bytes:',new.stat().st_size,flush=True)
    print('Encoder outcome:',report['state'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['preflight','submit','resume']);p.add_argument('--bundle',type=Path,default=DEFAULT);args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.action=='resume':receipt=t1.read(OUT/'job-receipt.json');require(receipt['endpoint_id']==endpoint_id()=='4isntrues2dcjp','Wrong endpoint');client=old.connection(receipt['endpoint_id'])
    else:
        client,revision=preflight(args.bundle)
        if args.action=='preflight':return
        receipt=submit(client,revision,args.bundle)
    fetch(client,receipt)
if __name__=='__main__':main()
