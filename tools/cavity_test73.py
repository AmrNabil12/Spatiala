"""One queue job, strict deployment preflight, safe resume and checked evidence."""
import argparse
import shutil
import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

import httpx
from tools import cavity_test1 as t1
from tools import cavity_test3 as old
from pipeline.job_protocol import SCHEMA_VERSION, identifier
from pipeline.runpod_queue_client import save_receipt
from runpod.cavity_test73 import (MODE, FLAGS, JOB, INDEX_SHA, GUIDE_JOB, GUIDE_INDEX,
    validate_manifest58, identity, require, BUDGET, check_index, download_checked, package_parts)

SOURCE = old.SOURCE
OUT = t1.ROOT/'output/cavity-test73'


def preflight(ref):
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=t1.ROOT,text=True).strip()
    sha = git('rev-parse','HEAD')
    require(git('branch','--show-current')=='diagnose/cavity-preservation' and
            git('rev-parse','origin/diagnose/cavity-preservation')==sha and
            not git('status','--porcelain','--untracked-files=no'),'Expected clean pushed diagnostic branch')
    deployment = t1.read(t1.ROOT/'output/cavity-test2'/'deployment.json')
    receipt = t1.read(t1.ROOT/'output/cavity-test2'/'job-receipt.json')
    endpoint = deployment['endpoint_id']
    require(endpoint==receipt['endpoint_id'] and endpoint!=t1.PRODUCTION and
            re.fullmatch('[a-zA-Z0-9_-]{8,64}',endpoint),'Expected original isolated diagnostic endpoint')
    require(os.getenv('RUNPOD_API_KEY'),'Load RUNPOD_API_KEY in this PowerShell session')
    with httpx.Client(headers={'Authorization':'Bearer '+os.environ['RUNPOD_API_KEY']},timeout=30) as api:
        actual = api.get(t1.API+'/'+endpoint).raise_for_status().json()
    env = actual['env']
    require(actual['id']==endpoint and actual['image']==t1.IMAGE+sha and env.get('commit_id')==sha,
            'Diagnostic image or commit_id mismatch')
    mismatches = [k for k,v in FLAGS.items() if env.get(k)!=v]
    require(not mismatches,'Endpoint flag mismatch: '+', '.join(mismatches))
    require(env.get('SPATIALA_VOLUME_QUOTA_BYTES')=='24000000000' and
            actual['workers']['min']==0 and actual['workers']['max']==1 and
            (t1.VOLUME in actual.get('networkVolumes',[]) or any(
             m['volumeId']==t1.VOLUME for m in actual.get('mounts',{}).get('network',[]))),
            'Diagnostic scaling, quota or volume mismatch')
    client = old.connection(endpoint)
    require(client.execution_timeout_ms()==1800000,'Expected 1800-second execution timeout')
    require(client.volume.json('queue-jobs/'+JOB+'/manifest.json')==ref.manifest,
            'Historical source manifest missing or changed')
    gm=validate_manifest58(client.volume.json('queue-jobs/'+GUIDE_JOB+'/diagnostic-manifest.json'))
    require(client.volume.json(gm['profile_prefix']+'index.json') is not None,'Test 58 source index is missing')
    # Cheap remote quota estimate before spending GPU credits. The worker also
    # checks authoritative mounted filesystem usage and reserves 2 GiB headroom.
    used=sum(int(obj['Size']) for page in client.volume.client.get_paginator('list_objects_v2').paginate(Bucket=client.volume.bucket)
             for obj in page.get('Contents',[]))
    require(24000000000-used>=2*1024**3+BUDGET,'Insufficient volume quota for mesh capture; preserve all source jobs')
    require(shutil.disk_usage(OUT).free>=2*BUDGET+1024**3,'Need at least 3 GiB free local disk for capture/downloads')
    print('Volume object usage bytes:',used,'; capture headroom verified',flush=True)
    print('Test 73 deployment and both source manifests verified (no submission)',flush=True)
    return client,sha


def submit(client,revision,ref):
    path = OUT/'job-receipt.json'
    require(not path.exists(),'Receipt exists; resume, never submit twice')
    job = uuid.uuid4().hex
    receipt = dict(client_job_id=job,source_job_id=JOB,source_index_sha256=INDEX_SHA,
        request_fingerprint=identity(ref.input_sha,ref.params,JOB,INDEX_SHA),revision=revision,
        endpoint_id=client.settings.endpoint_id,state='SUBMISSION_UNKNOWN',diagnostic=MODE)
    with path.open('x') as stream:
        json.dump(receipt,stream); stream.flush(); os.fsync(stream.fileno())
    try:
        answer = client._api('POST','run',json={'input':dict(schema_version=SCHEMA_VERSION,
            diagnostic=MODE,client_job_id=job,source_job_id=JOB,source_index_sha256=INDEX_SHA),
            'policy':{'executionTimeout':1800000,'ttl':86400000}})
        q = answer['id']
        require(isinstance(q,str) and re.fullmatch('[a-zA-Z0-9_-]{1,128}',q),'Invalid queue ID')
    except (httpx.HTTPError,KeyError,ValueError) as error:
        raise RuntimeError('Submission uncertain; retain receipt and reconcile, do not resubmit') from error
    receipt.update(queue_id=q,state=answer.get('status','IN_QUEUE'))
    save_receipt(path,receipt)
    return receipt


def fetch(client,receipt,ref):
    job = identifier(receipt['client_job_id'])
    require(receipt['diagnostic']==MODE and receipt['source_job_id']==JOB and
            receipt['source_index_sha256']==INDEX_SHA and
            receipt['request_fingerprint']==identity(ref.input_sha,ref.params,JOB,INDEX_SHA),'Receipt mismatch')
    base = 'queue-jobs/'+job+'/'
    until = time.monotonic()+3600
    state = None
    while time.monotonic()<until:
        manifest = client.volume.json(base+'diagnostic-manifest.json')
        if manifest is not None: break
        status = client.volume.json(base+'status.json')
        if status and status.get('status')=='FAILED':
            raise RuntimeError('Diagnostic failed: '+str(status.get('error',''))[:1000])
        q = receipt.get('queue_id')
        if q:
            require(re.fullmatch('[a-zA-Z0-9_-]{1,128}',q),'Invalid queue ID')
            answer = client._api('GET','status/'+q)
            new = answer.get('status')
            if new!=state:
                print('Test 73',job,new,flush=True); state=new
            if new in ('FAILED','CANCELLED','TIMED_OUT'):
                raise RuntimeError('Queue terminal state '+new+'; inspect worker logs, do not resubmit')
        time.sleep(5)
    else: raise TimeoutError('Local polling timeout; use resume, not submit')
    attempt = identifier(manifest['attempt_id'])
    prefix = base+'attempts/'+attempt+'/cavity-test73/'
    require(manifest['status']=='diagnostic_completed' and manifest['diagnostic']==MODE and
            manifest['job_id']==job and manifest['source_job_id']==JOB and
            manifest['source_index_sha256']==INDEX_SHA and manifest['request_fingerprint']==receipt['request_fingerprint'] and
            manifest['revision']==receipt['revision'] and manifest['guide_job_id']==GUIDE_JOB and manifest['guide_index_sha256']==GUIDE_INDEX and manifest['profile_prefix']==prefix,'Unexpected manifest identity')
    folder = OUT/attempt; folder.mkdir(exist_ok=True)
    def download(name,limit,sha,expected=None):
        download_checked(client.volume.client,client.volume.bucket,prefix+name,folder/name,limit,sha,expected)
    download('index.json',1024**2,manifest['index_sha256'])
    index=check_index(t1.read(folder/'index.json'))
    size=sum(item['bytes'] for item in index.values())
    require(shutil.disk_usage(folder).free>=2*size+1024**3,'Insufficient local disk space for evidence and split archives')
    for i,(name,item) in enumerate(index.items(),1):
        download(name,item['bytes'],item['sha256'],item['bytes'])
        if i%10==0 or i==len(index): print('Verified downloads',i,'/',len(index),flush=True)
    report=t1.read(folder/'report.json')
    for key in ('job_id','attempt_id','request_fingerprint','source_index_sha256','guide_job_id','guide_index_sha256','revision','outcome','complete'):
        require(report[key]==manifest[key],'Report mismatch: '+key)
    memory=client.volume.json(base+'attempts/'+attempt+'/device-memory.json')
    require(memory==manifest['device_memory'] and memory['observed_within_budget'],'Memory report mismatch')
    save_receipt(folder/'diagnostic-manifest.json',manifest)
    save_receipt(folder/'device-memory.json',memory)
    paths=package_parts(folder,OUT/'job-receipt.json',OUT,attempt)
    print('Test 73 outcome:',manifest['outcome'],'complete:',manifest['complete'],flush=True)
    for path in paths: print('Evidence archive:',path,'bytes:',path.stat().st_size,flush=True)



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('verify','preflight','submit','resume'))
    parser.add_argument('--source',type=Path,default=SOURCE)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    ref=old.reference(args.source)
    ref.preflight_arrays()
    if args.action=='verify':
        print('Historical arrays verified; no GPU submission'); return
    if args.action in ('preflight','submit'):
        client,revision=preflight(ref)
        if args.action=='preflight': return
        receipt=submit(client,revision,ref)
    else:
        receipt=t1.read(OUT/'job-receipt.json')
        endpoint=receipt['endpoint_id']
        require(endpoint!=t1.PRODUCTION and endpoint==t1.read(t1.ROOT/'output/cavity-test2'/'deployment.json')['endpoint_id'],
                'Receipt endpoint mismatch')
        client=old.connection(endpoint)
    fetch(client,receipt,ref)


if __name__=='__main__': main()
