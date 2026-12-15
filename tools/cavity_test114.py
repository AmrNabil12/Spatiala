"""One pinned Test 114 queue job; preflight, submission, verified resume."""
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
from runpod import cavity_test114 as t
from runpod.cavity_test73 import check_index,download_checked,package_parts
OUT=t1.ROOT/'output/cavity-test114'
SOURCE=t1.ROOT/'output/cavity-test102'/t.SOURCE_ATTEMPT
BASELINE=t1.ROOT/'output/cavity-test87'/'slot_recess'/t.previous.SOURCE_ATTEMPT
require=t.require

def preflight(source,baseline):
    def git(*args):return subprocess.check_output(['git',*args],cwd=t1.ROOT,text=True).strip()
    revision=git('rev-parse','HEAD');require(git('branch','--show-current')=='diagnose/cavity-preservation' and git('rev-parse','origin/diagnose/cavity-preservation')==revision and not git('status','--porcelain','--untracked-files=no'),'Expected clean pushed diagnostic branch')
    manifest=t1.read(source/'diagnostic-manifest.json');bm=t1.read(baseline/'diagnostic-manifest.json');ref=t.load_source(source,manifest,baseline,bm);t.verify_inputs(ref)
    endpoint=endpoint_id();require(os.getenv('RUNPOD_API_KEY'),'Load RUNPOD_API_KEY in this PowerShell session')
    with httpx.Client(headers={'Authorization':'Bearer '+os.environ['RUNPOD_API_KEY']},timeout=30) as api:actual=api.get(t1.API+'/'+endpoint).raise_for_status().json()
    env=actual['env'];require(actual['id']==endpoint and actual['image']==t1.IMAGE+revision and env.get('commit_id')==revision,'Diagnostic image or commit_id mismatch')
    bad=[k for k,v in t.FLAGS.items() if env.get(k)!=v];require(not bad,'Endpoint flag mismatch: '+', '.join(bad))
    require(env.get('SPATIALA_VOLUME_QUOTA_BYTES')=='24000000000' and actual['workers']['min']==0 and actual['workers']['max']==1 and (t1.VOLUME in actual.get('networkVolumes',[]) or any(m['volumeId']==t1.VOLUME for m in actual.get('mounts',{}).get('network',[]))),'Diagnostic scaling, quota or volume mismatch')
    client=old.connection(endpoint);require(client.execution_timeout_ms()==1800000,'Expected 1800-second execution timeout');v=client.volume
    require(v.json('queue-jobs/'+t.SOURCE_JOB+'/diagnostic-manifest.json')==manifest and v.json('queue-jobs/'+t.previous.SOURCE_JOB+'/diagnostic-manifest.json')==bm,'Remote historical manifest changed')
    with v.client.get_object(Bucket=v.bucket,Key=t.SOURCE_PREFIX+'index.json')['Body'] as f:raw=f.read(1024**2+1)
    require(len(raw)<=1024**2 and t.sha(raw)==t.SOURCE_INDEX,'Remote source index mismatch')
    for name in t.REQUIRED:
        require(v.client.head_object(Bucket=v.bucket,Key=t.SOURCE_PREFIX+name)['ContentLength']==ref['index'][name]['bytes'],'Missing or wrong-size source artifact '+name)
    with v.client.get_object(Bucket=v.bucket,Key=t.previous.SOURCE_PREFIX+'index.json')['Body'] as f:raw=f.read(1024**2+1)
    require(len(raw)<=1024**2 and t.sha(raw)==t.previous.SOURCE_INDEX,'Remote baseline index mismatch')
    for name in t.previous.REQUIRED:
        require(v.client.head_object(Bucket=v.bucket,Key=t.previous.SOURCE_PREFIX+name)['ContentLength']==ref['base']['index'][name]['bytes'],'Missing or wrong-size baseline artifact '+name)
    used=sum(int(obj['Size']) for page in v.client.get_paginator('list_objects_v2').paginate(Bucket=v.bucket) for obj in page.get('Contents',[]));free=24000000000-used
    print('Volume used:',used,'bytes; available:',free,'bytes',flush=True)
    require(free>=2*1024**3+t.BUDGET,'Insufficient volume quota; preserve prior evidence');require(shutil.disk_usage(OUT).free>=2*t.BUDGET+1024**3,'Insufficient local disk')
    print('Test 114 source arrays, image-assisted proposals, deployment and storage verified; no GPU submission',flush=True);return client,revision

def submit(client,revision):
    path=OUT/'job-receipt.json';require(not path.exists(),'Receipt exists; resume, never submit twice');job=uuid.uuid4().hex;receipt=dict(client_job_id=job,source_job_id=t.SOURCE_JOB,source_index_sha256=t.SOURCE_INDEX,request_fingerprint=t.identity(),revision=revision,endpoint_id=client.settings.endpoint_id,state='SUBMISSION_UNKNOWN',diagnostic=t.MODE,input_sha256=t.INPUT_SHA)
    with path.open('x') as f:json.dump(receipt,f);f.flush();os.fsync(f.fileno())
    answer=client._api('POST','run',json={'input':dict(schema_version=SCHEMA_VERSION,diagnostic=t.MODE,client_job_id=job,source_job_id=t.SOURCE_JOB,source_index_sha256=t.SOURCE_INDEX),'policy':{'executionTimeout':1800000,'ttl':86400000}});q=answer['id'];require(isinstance(q,str) and re.fullmatch('[a-zA-Z0-9_-]{1,128}',q),'Invalid queue ID; reconcile, never resubmit');receipt.update(queue_id=q,state=answer.get('status','IN_QUEUE'));save_receipt(path,receipt);return receipt

def fetch(client,receipt):
    job=identifier(receipt['client_job_id']);base='queue-jobs/'+job+'/';require(receipt['diagnostic']==t.MODE and receipt['source_job_id']==t.SOURCE_JOB and receipt['source_index_sha256']==t.SOURCE_INDEX and receipt['request_fingerprint']==t.identity() and receipt['input_sha256']==t.INPUT_SHA,'Receipt mismatch');state=None;until=time.monotonic()+3600
    while time.monotonic()<until:
        m=client.volume.json(base+'diagnostic-manifest.json')
        if m is not None:break
        status=client.volume.json(base+'status.json')
        if status and status.get('status')=='FAILED':raise RuntimeError('Diagnostic failed: '+str(status.get('error',''))[:1000])
        q=receipt.get('queue_id');require(isinstance(q,str) and re.fullmatch('[a-zA-Z0-9_-]{1,128}',q),'Unknown submission state; reconcile, do not resubmit');answer=client._api('GET','status/'+q);new=answer.get('status')
        if new!=state:print('Test 114',job,new,flush=True);state=new
        if new in ('FAILED','CANCELLED','TIMED_OUT'):raise RuntimeError('Queue terminal state '+new+'; preserve receipt')
        time.sleep(5)
    else:raise TimeoutError('Local polling timeout; resume, not submit')
    attempt=identifier(m['attempt_id']);prefix=base+'attempts/'+attempt+'/cavity-test114/'
    require(m['status']=='diagnostic_completed' and m['complete'] is True and m['outcome']=='image_assisted_support_completed' and m['job_id']==job and m['profile_prefix']==prefix and m['spec']==t.SPEC and all(m[k]==receipt[k] for k in ('diagnostic','input_sha256','source_job_id','source_index_sha256','request_fingerprint','revision')),'Unexpected manifest identity')
    dest=OUT/attempt;dest.mkdir(exist_ok=True)
    def download(n,limit,digest,size=None):download_checked(client.volume.client,client.volume.bucket,prefix+n,dest/n,limit,digest,size)
    download('index.json',1024**2,m['index_sha256']);idx=check_index(t1.read(dest/'index.json'));size=sum(x['bytes'] for x in idx.values());require(shutil.disk_usage(dest).free>=2*size+1024**3,'Insufficient local disk')
    for i,(name,item) in enumerate(idx.items(),1):
        download(name,item['bytes'],item['sha256'],item['bytes'])
        if i%10==0 or i==len(idx):print('Verified downloads',i,'/',len(idx),flush=True)
    report=t1.read(dest/'report.json');require(all(report[k]==m[k] for k in ('job_id','attempt_id','revision','request_fingerprint','source_job_id','source_index_sha256','input_sha256','diagnostic','spec','complete','outcome')) and report['baseline_exact'] is True and report['decoded_resolution']==1536,'Baseline replay or report mismatch')
    memory=client.volume.json(base+'attempts/'+attempt+'/device-memory.json');require(memory==m['device_memory'] and memory['observed_within_budget'],'Memory report mismatch');save_receipt(dest/'diagnostic-manifest.json',m);save_receipt(dest/'device-memory.json',memory)
    for p in package_parts(dest,OUT/'job-receipt.json',OUT,attempt):
        new=p.with_name(p.name.replace('-test73-','-test114-'));os.replace(p,new);print('Evidence archive:',new,'bytes:',new.stat().st_size,flush=True)

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['preflight','submit','resume']);p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--baseline',type=Path,default=BASELINE);args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.action=='resume':receipt=t1.read(OUT/'job-receipt.json');require(receipt['endpoint_id']==endpoint_id(),'Wrong endpoint');client=old.connection(receipt['endpoint_id'])
    else:
        client,revision=preflight(args.source,args.baseline)
        if args.action=='preflight':return
        receipt=submit(client,revision)
    fetch(client,receipt)
if __name__=='__main__':main()
