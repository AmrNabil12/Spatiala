"""Local CPU ablation, then one stage-only GPU Test 3. Never resubmit on resume."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid
import zipfile

import httpx

from tools import cavity_test1 as t1
from tools import cavity_test2 as t2
from pipeline.config import Trellis2Settings
from pipeline.job_protocol import SCHEMA_VERSION, identifier, sha256_file
from pipeline.runpod_queue_client import RunpodQueueClient, save_receipt
from pipeline.volume_store import VolumeStore
from runpod.cavity_depth import BUDGET, DepthRaster
from runpod.cavity_test3 import MODE, FLAGS, Reference, identity, cpu_experiment, require

SOURCE_JOB="e8a41de94ee743e88eb2cc65fb4b7b1f"
SOURCE_ATTEMPT="a710d1f3a5464831affd4e004deddbc6"
SOURCE_INDEX="31719d7b72fdcbf1c8a9b8902493a3d76876556bc7ce80803d4191a6776ec346"
SOURCE=t1.ROOT/"output/cavity-test2"/SOURCE_ATTEMPT
OUT=t1.ROOT/"output/cavity-test3"


def reference(folder):
    m=t1.read(folder/"manifest.json")
    require(m["job_id"]==SOURCE_JOB and m["attempt_id"]==SOURCE_ATTEMPT,
            "Expected the exact motherboard Test 2 source")
    t2.verify_index(folder,SOURCE_INDEX)
    return Reference(folder,m,SOURCE_INDEX)


def cpu(ref,view):
    lib=t1.OUT/"libgeometry_depth.so"
    if not lib.exists():
        t1.OUT.mkdir(parents=True,exist_ok=True)
        subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC",
                        str(t1.ROOT/"runpod/geometry_depth.cpp"),"-o",str(lib)],check=True)
    result=cpu_experiment(ref,OUT,DepthRaster(lib),view)
    archive=OUT/"cpu-test3.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        z.write(OUT/"cpu-report.json","cpu-report.json")
        if result["baseline_passed"]:
            for p in sorted(OUT.glob("cpu-band*.npz")):
                z.write(p,p.name)
    print("CPU evidence:",archive,"baseline parity:",result["baseline_passed"])
    require(result["baseline_passed"],"CPU crop does not reproduce Test 2; no GPU submission")


def connection(endpoint):
    settings=Trellis2Settings(endpoint_id=endpoint,api_key=os.getenv("RUNPOD_API_KEY"),
        pipeline_type="1536_cascade",enhance_2d=False,s3_bucket=t1.VOLUME,
        s3_endpoint="https://s3api-us-il-1.runpod.io",s3_region="us-il-1")
    return RunpodQueueClient(settings,VolumeStore(settings))


def preflight(ref):
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=t1.ROOT,text=True).strip()
    sha=git("rev-parse","HEAD")
    require(git("branch","--show-current")=="diagnose/cavity-preservation" and
            git("rev-parse","origin/diagnose/cavity-preservation")==sha and
            sha!=ref.manifest["revision"] and not git("status","--porcelain","--untracked-files=no"),
            "Pull the clean Test 3 diagnostic branch first")
    cpu_report=t1.read(OUT/"cpu-report.json")
    require(cpu_report["source_index_sha256"]==SOURCE_INDEX and cpu_report["baseline_passed"],
            "Run the local CPU test first")
    old=t1.read(t1.ROOT/"output/cavity-test2"/"deployment.json")
    old_receipt=t1.read(t1.ROOT/"output/cavity-test2"/"job-receipt.json")
    endpoint=old["endpoint_id"]
    require(endpoint==old_receipt["endpoint_id"] and endpoint!=t1.PRODUCTION
            and re.fullmatch("[a-zA-Z0-9_-]{8,64}",endpoint),"Expected the isolated Test 2 endpoint")
    require(os.getenv("RUNPOD_API_KEY"),"Load RUNPOD_API_KEY into PowerShell")
    with httpx.Client(headers={"Authorization":"Bearer "+os.environ["RUNPOD_API_KEY"]},timeout=30) as api:
        actual=api.get(t1.API+"/"+endpoint).raise_for_status().json()
    env=actual["env"]
    require(actual["id"]==endpoint and actual["image"]==t1.IMAGE+sha and env.get("commit_id")==sha
            and all(env.get(k)==v for k,v in FLAGS.items())
            and actual["workers"]["min"]==0 and actual["workers"]["max"]==1
            and (t1.VOLUME in actual.get("networkVolumes",[]) or any(
                m["volumeId"]==t1.VOLUME for m in actual.get("mounts",{}).get("network",[]))),
            "Diagnostic endpoint image/env/scaling/volume mismatch")
    client=connection(endpoint)
    require(client.execution_timeout_ms()==1800000,"Expected 1800-second execution timeout")
    remote=client.volume.json("queue-jobs/"+SOURCE_JOB+"/manifest.json")
    require(remote==ref.manifest,"Source Test 2 manifest missing or changed on network volume")
    return client,sha


def submit(ref):
    path=OUT/"job-receipt.json"
    require(not path.exists(),"Receipt exists; use resume, never submit again")
    client,revision=preflight(ref)
    job=uuid.uuid4().hex
    fp=identity(ref.input_sha,ref.params,SOURCE_JOB,SOURCE_INDEX)
    receipt=dict(client_job_id=job,source_job_id=SOURCE_JOB,source_index_sha256=SOURCE_INDEX,
        request_fingerprint=fp,revision=revision,endpoint_id=client.settings.endpoint_id,
        state="SUBMISSION_UNKNOWN",diagnostic=MODE)
    # Exclusive durable receipt before calling RunPod. An ambiguous response
    # must be reconciled, not automatically retried.
    with path.open("x") as stream:
        json.dump(receipt,stream)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        answer=client._api("POST","run",json={"input":dict(schema_version=SCHEMA_VERSION,
            diagnostic=MODE,client_job_id=job,source_job_id=SOURCE_JOB,source_index_sha256=SOURCE_INDEX),
            "policy":{"executionTimeout":1800000,"ttl":86400000}})
        q=answer["id"]
        require(isinstance(q,str) and re.fullmatch("[a-zA-Z0-9_-]{1,128}",q),"Invalid queue ID")
    except (httpx.HTTPError,KeyError,ValueError) as error:
        raise RuntimeError("Submission uncertain; retain receipt and use resume; do not resubmit") from error
    receipt.update(queue_id=q,state=answer.get("status","IN_QUEUE"))
    save_receipt(path,receipt)
    return client,receipt


def fetch(client,receipt,ref):
    job=identifier(receipt["client_job_id"])
    require(receipt["source_job_id"]==SOURCE_JOB and receipt["source_index_sha256"]==SOURCE_INDEX
            and receipt["request_fingerprint"]==identity(ref.input_sha,ref.params,SOURCE_JOB,SOURCE_INDEX),
            "Receipt source mismatch")
    base="queue-jobs/"+job+"/"
    until=time.monotonic()+3600
    state=None
    while time.monotonic()<until:
        manifest=client.volume.json(base+"diagnostic-manifest.json")
        if manifest is not None:
            break
        status=client.volume.json(base+"status.json")
        if status and status.get("status")=="FAILED":
            raise RuntimeError("Diagnostic failed: "+str(status.get("error",""))[:300])
        q=receipt.get("queue_id")
        if q:
            require(re.fullmatch("[a-zA-Z0-9_-]{1,128}",q),"Invalid queue ID")
            answer=client._api("GET","status/"+q)
            new=answer.get("status")
            if new!=state:
                print("Test 3",job,new,flush=True)
                state=new
            if new in ("FAILED","CANCELLED","TIMED_OUT"):
                raise RuntimeError("Queue terminal state "+new+"; inspect worker logs, do not resubmit")
            if new=="COMPLETED":
                # Race with S3 metadata propagation: verify the durable object.
                manifest=client.volume.json(base+"diagnostic-manifest.json")
                require(manifest is not None,"Queue completed without diagnostic manifest; resume later")
                break
        time.sleep(5)
    else:
        raise TimeoutError("Local polling timeout; use resume, not submit")
    attempt=identifier(manifest["attempt_id"])
    prefix=base+"attempts/"+attempt+"/cavity-test3/"
    require(manifest["status"]=="diagnostic_completed" and manifest["diagnostic"]==MODE
            and manifest["job_id"]==job and manifest["source_job_id"]==SOURCE_JOB
            and manifest["source_index_sha256"]==SOURCE_INDEX
            and manifest["request_fingerprint"]==receipt["request_fingerprint"]
            and manifest["revision"]==receipt["revision"] and manifest["profile_prefix"]==prefix,
            "Unexpected diagnostic manifest identity")
    folder=OUT/attempt
    folder.mkdir(exist_ok=True)
    save_receipt(folder/"diagnostic-manifest.json",manifest)

    def download(name,limit,sha,expected=None):
        require(re.fullmatch("[a-zA-Z0-9_-]+\\.(?:json|npz|png|txt)",name),"Invalid artifact name")
        with client.volume.client.get_object(Bucket=client.volume.bucket,Key=prefix+name)["Body"] as stream:
            data=stream.read(limit+1)
        require(len(data)<=limit and (expected is None or len(data)==expected)
                and hashlib.sha256(data).hexdigest()==sha,"Artifact checksum mismatch: "+name)
        (folder/name).write_bytes(data)

    download("index.json",1024**2,manifest["index_sha256"])
    index=t1.read(folder/"index.json")
    require(len(index)<=512 and sum(x["bytes"] for x in index.values())<=BUDGET,"Evidence budget exceeded")
    for name,item in index.items():
        require(name not in ("index.json","diagnostic-manifest.json","device-memory.json")
                and 0<=item["bytes"]<=BUDGET,"Reserved or oversized artifact")
        download(name,item["bytes"],item["sha256"],item["bytes"])
    report=t1.read(folder/"report.json")
    require(report["job_id"]==job and report["attempt_id"]==attempt
            and report["request_fingerprint"]==receipt["request_fingerprint"]
            and report["source_index_sha256"]==SOURCE_INDEX and report["revision"]==receipt["revision"]
            and report["outcome"]==manifest["outcome"] and report["complete"]==manifest["complete"],
            "Report identity mismatch")
    memory=client.volume.json(base+"attempts/"+attempt+"/device-memory.json")
    require(memory==manifest["device_memory"] and memory["observed_within_budget"],
            "Device memory report mismatch")
    save_receipt(folder/"device-memory.json",memory)
    archive=OUT/(attempt+"-test3.zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for name in [*index,"index.json","diagnostic-manifest.json","device-memory.json"]:
            z.write(folder/name,name)
        z.write(OUT/"job-receipt.json","job-receipt.json")
        if (OUT/"cpu-test3.zip").is_file():
            z.write(OUT/"cpu-test3.zip","cpu-test3.zip")
    print("Test 3 evidence:",archive,"outcome:",manifest["outcome"],"complete:",manifest["complete"])
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("cpu","submit","resume"))
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--view",default="rear")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    ref=reference(args.source)
    if args.action=="cpu":
        cpu(ref,args.view)
        return
    if args.action=="submit":
        client,receipt=submit(ref)
    else:
        receipt=t1.read(OUT/"job-receipt.json")
        require(receipt["diagnostic"]==MODE and receipt["endpoint_id"]!=t1.PRODUCTION,"Invalid receipt")
        client=connection(receipt["endpoint_id"])
    fetch(client,receipt,ref)


if __name__=="__main__":
    main()
