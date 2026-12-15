"""One independent input per queue job; strict preflight and durable resume."""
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
from pipeline.job_protocol import SCHEMA_VERSION, identifier
from pipeline.runpod_queue_client import save_receipt
from runpod import cavity_test87 as t
from runpod.cavity_test73 import file_sha,check_index,download_checked,package_parts

OUT=t1.ROOT/'output/cavity-test87'
CASES={
    'box_closed':'ba358b9de2720342063200e0407a7e0826884a1f340471ea067fab43eb3bb1c5',
    'box_recess':'ff919705acc179318e5b5d8d2b5a5f7fa367749b2b9219d5ecc490e1a73233e5',
    'round_closed':'c71aa1c7bb309207f556e88a74fbd66e4d20537d7e4907d41c8ff1b496d5e832',
    'round_recess':'b3008fefc5c0ebe6841447dd33a3a0b79e237f2c164c4a0591f2abae3f490c3c',
    'slot_closed':'2474404bd84409ffb90839690e860d04149367fb4f7b39728eefda0463ed9b6d',
    'slot_recess':'dc85e5ab04d910283b1968c6344c1fe039c48dffd080c216fae87a73e7e10fb6',
    'slot_through':'fb4001b3ca27329f46f52dacc75da60b55492bc0c9650578a72e5932edadab7f',
    'holdout_box52_a':'8eea5c6ef852228d6b58e9a9e61e18a73a5b3a92c24e6eeaa5436bfc0373926c',
    'holdout_box52_b':'042b8d80ef1da14a2396f2793c4a29cdc2b822e38b0f676169283731db5466d6',
}
require=t.require


def endpoint_id():
    deployment=t1.read(t1.ROOT/'output/cavity-test2'/'deployment.json')
    receipt=t1.read(t1.ROOT/'output/cavity-test2'/'job-receipt.json')
    endpoint=deployment['endpoint_id']
    require(endpoint==receipt['endpoint_id'] and endpoint!=t1.PRODUCTION and
            re.fullmatch('[a-zA-Z0-9_-]{8,64}',endpoint),'Expected isolated diagnostic endpoint')
    return endpoint


def preflight(source,sha,case):
    def git(*args):return subprocess.check_output(['git',*args],cwd=t1.ROOT,text=True).strip()
    revision=git('rev-parse','HEAD')
    require(git('branch','--show-current')=='diagnose/cavity-preservation' and
            git('rev-parse','origin/diagnose/cavity-preservation')==revision and
            not git('status','--porcelain','--untracked-files=no'),'Expected clean pushed diagnostic branch')
    require(source.is_file() and file_sha(source)==sha,'Benchmark input checksum mismatch')
    endpoint=endpoint_id();require(os.getenv('RUNPOD_API_KEY'),'Load RUNPOD_API_KEY in this PowerShell session')
    with httpx.Client(headers={'Authorization':'Bearer '+os.environ['RUNPOD_API_KEY']},timeout=30) as api:
        actual=api.get(t1.API+'/'+endpoint).raise_for_status().json()
    env=actual['env']
    require(actual['id']==endpoint and actual['image']==t1.IMAGE+revision and env.get('commit_id')==revision,'Diagnostic image or commit_id mismatch')
    mismatches=[k for k,v in t.FLAGS.items() if env.get(k)!=v]
    require(not mismatches,'Endpoint flag mismatch: '+', '.join(mismatches))
    require(env.get('SPATIALA_VOLUME_QUOTA_BYTES')=='24000000000' and actual['workers']['min']==0 and actual['workers']['max']==1 and
            (t1.VOLUME in actual.get('networkVolumes',[]) or any(m['volumeId']==t1.VOLUME for m in actual.get('mounts',{}).get('network',[]))),
            'Diagnostic scaling, quota or volume mismatch')
    client=old.connection(endpoint)
    require(client.execution_timeout_ms()==1800000,'Expected 1800-second execution timeout')
    used=sum(int(obj['Size']) for page in client.volume.client.get_paginator('list_objects_v2').paginate(Bucket=client.volume.bucket) for obj in page.get('Contents',[]))
    # Reserve both members of the selected family; never remove earlier evidence.
    family,truth=case.rsplit('_',1)
    paired=OUT/(family+'_closed')/'job-receipt.json'
    count=2 if truth=='recess' and not paired.exists() else 1
    require(24000000000-used>=2*1024**3+count*t.BUDGET,'Insufficient volume quota; preserve earlier evidence and report usage')
    require(shutil.disk_usage(OUT).free>=2*count*t.BUDGET+1024**3,'Insufficient local disk')
    print('Test 87 preflight passed; volume object usage:',used,'bytes; no GPU submission',flush=True)
    return client,revision


def submit(client,revision,source,sha,folder):
    path=folder/'job-receipt.json';require(not path.exists(),'Receipt exists; resume, never submit twice')
    job=uuid.uuid4().hex;receipt=dict(client_job_id=job,input_sha256=sha,revision=revision,
        request_fingerprint=t.identity(sha),endpoint_id=client.settings.endpoint_id,state='STAGING',diagnostic=t.MODE)
    # Persist job identity before staging or submission. If staging fails, operator reconciliation is required.
    with path.open('x') as f:json.dump(receipt,f);f.flush();os.fsync(f.fileno())
    client.volume.upload('queue-jobs/'+job+'/input.png',source)
    receipt['state']='SUBMISSION_UNKNOWN';save_receipt(path,receipt)
    answer=client._api('POST','run',json={'input':dict(schema_version=SCHEMA_VERSION,diagnostic=t.MODE,
        client_job_id=job,input_sha256=sha),'policy':{'executionTimeout':1800000,'ttl':86400000}})
    q=answer['id'];require(isinstance(q,str) and re.fullmatch('[a-zA-Z0-9_-]{1,128}',q),'Invalid queue ID; reconcile, do not resubmit')
    receipt.update(queue_id=q,state=answer.get('status','IN_QUEUE'));save_receipt(path,receipt);return receipt


def fetch(client,receipt,sha,folder):
    job=identifier(receipt['client_job_id']);base='queue-jobs/'+job+'/'
    require(receipt['diagnostic']==t.MODE and receipt['input_sha256']==sha and receipt['request_fingerprint']==t.identity(sha),'Receipt mismatch')
    state=None;until=time.monotonic()+3600
    while time.monotonic()<until:
        manifest=client.volume.json(base+'diagnostic-manifest.json')
        if manifest is not None:break
        status=client.volume.json(base+'status.json')
        if status and status.get('status')=='FAILED':raise RuntimeError('Diagnostic failed: '+str(status.get('error',''))[:1000])
        q=receipt.get('queue_id')
        if q:
            require(re.fullmatch('[a-zA-Z0-9_-]{1,128}',q),'Invalid queue ID')
            answer=client._api('GET','status/'+q);new=answer.get('status')
            if new!=state:print('Test 87',job,new,flush=True);state=new
            if new in ('FAILED','CANCELLED','TIMED_OUT'):raise RuntimeError('Queue terminal state '+new+'; preserve receipt')
        else:raise RuntimeError('Unknown submission state: reconcile with operator; do not resubmit')
        time.sleep(5)
    else:raise TimeoutError('Local polling timeout; resume, not submit')
    attempt=identifier(manifest['attempt_id']);prefix=base+'attempts/'+attempt+'/cavity-test87/'
    require(manifest['status']=='diagnostic_completed' and manifest['diagnostic']==t.MODE and manifest['job_id']==job and
        manifest['complete'] is True and manifest['outcome']=='baseline_capture_completed' and manifest['input_sha256']==sha and
        manifest['request_fingerprint']==receipt['request_fingerprint'] and manifest['revision']==receipt['revision'] and
        manifest['profile_prefix']==prefix and manifest['spec']==t.SPEC,'Unexpected manifest identity')
    dest=folder/attempt;dest.mkdir(exist_ok=True)
    def download(n,limit,digest,size=None):download_checked(client.volume.client,client.volume.bucket,prefix+n,dest/n,limit,digest,size)
    download('index.json',1024**2,manifest['index_sha256']);index=check_index(t1.read(dest/'index.json'))
    size=sum(i['bytes'] for i in index.values());require(shutil.disk_usage(dest).free>=2*size+1024**3,'Insufficient local disk for archive parts')
    for i,(name,item) in enumerate(index.items(),1):
        download(name,item['bytes'],item['sha256'],item['bytes'])
        if i%10==0 or i==len(index):print('Verified downloads',i,'/',len(index),flush=True)
    report=t1.read(dest/'report.json')
    for k in ('job_id','attempt_id','input_sha256','request_fingerprint','diagnostic','revision','complete','outcome','spec'):
        require(report[k]==manifest[k],'Report mismatch: '+k)
    require(report['raw_replay_exact'] is True and report['decoded_resolution']==1536,'Raw replay/resolution gate failed')
    memory=client.volume.json(base+'attempts/'+attempt+'/device-memory.json')
    require(memory==manifest['device_memory'] and memory['observed_within_budget'],'Memory report mismatch')
    save_receipt(dest/'diagnostic-manifest.json',manifest);save_receipt(dest/'device-memory.json',memory)
    for p in package_parts(dest,folder/'job-receipt.json',folder,attempt):
        new=p.with_name(p.name.replace('-test73-','-test87-'));os.replace(p,new);print('Evidence archive:',new,'bytes:',new.stat().st_size,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['preflight','submit','resume'])
    ap.add_argument('--case',choices=CASES,required=True);ap.add_argument('--benchmark',type=Path,required=True)
    args=ap.parse_args();sha=CASES[args.case];folder=OUT/args.case;folder.mkdir(parents=True,exist_ok=True)
    source=args.benchmark/(args.case+'.png')
    if args.action=='resume':
        receipt=t1.read(folder/'job-receipt.json');require(receipt['endpoint_id']==endpoint_id(),'Wrong endpoint');client=old.connection(receipt['endpoint_id'])
    else:
        client,revision=preflight(source,sha,args.case)
        if args.action=='preflight':return
        receipt=submit(client,revision,source,sha,folder)
    fetch(client,receipt,sha,folder)

if __name__=='__main__':main()
