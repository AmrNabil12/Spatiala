"""Submit a single Test 17B fixture-only native simplification job; safe resume."""
import argparse,hashlib,json,os,re,subprocess,time,uuid,zipfile
from pathlib import Path
import httpx
from tools import cavity_test1 as t1
from tools.cavity_test13 import connection
from pipeline.job_protocol import SCHEMA_VERSION,identifier
from pipeline.runpod_queue_client import save_receipt
from runpod.cavity_test17b import (MODE,FLAGS,SOURCE_JOB,SOURCE_INDEX,PACK_SHA,PACK_BYTES,PACK_NAME,
    identity,require,load_fixtures,validate_source_manifest,BASE,topology)

OUT=t1.ROOT/"output/cavity-test17b"
ENDPOINT="4isntrues2dcjp"
LIMIT=32*1024**2


def verify(path):
    fixtures=load_fixtures(path)
    for label,(v,f,o) in fixtures.items():
        band,_,_,_,nc,*_=BASE[label]
        r=topology(v,f,o,band)
        require(r["closed_topology_passed"] and r["signature"]["components"]==nc,"Prepared fixture topology mismatch")
        print("Verified",label,len(v),"vertices",len(f),"triangles",nc,"closed components",flush=True)


def preflight(path):
    def git(*args):return subprocess.check_output(["git",*args],cwd=t1.ROOT,text=True).strip()
    sha=git("rev-parse","HEAD")
    require(git("branch","--show-current")=="diagnose/cavity-preservation" and
            git("rev-parse","origin/diagnose/cavity-preservation")==sha and not git("status","--porcelain","--untracked-files=no"),
            "Pull the clean Test 17B diagnostic branch first")
    verify(path)
    require(os.getenv("RUNPOD_API_KEY"),"Load RUNPOD_API_KEY")
    require(ENDPOINT!=t1.PRODUCTION,"Never submit to production")
    with httpx.Client(headers={"Authorization":"Bearer "+os.environ["RUNPOD_API_KEY"]},timeout=30) as api:
        actual=api.get(t1.API+"/"+ENDPOINT).raise_for_status().json()
    env=actual["env"]
    require(actual["id"]==ENDPOINT and actual["image"]==t1.IMAGE+sha and env.get("commit_id")==sha
            and all(env.get(k)==v for k,v in FLAGS.items())
            and env.get("SPATIALA_VOLUME_QUOTA_BYTES")=="24000000000"
            and actual["workers"]["min"]==0 and actual["workers"]["max"]==1
            and (t1.VOLUME in actual.get("networkVolumes",[]) or any(
                m["volumeId"]==t1.VOLUME for m in actual.get("mounts",{}).get("network",[]))),
            "Diagnostic endpoint image/env/scaling/volume mismatch")
    client=connection(ENDPOINT)
    require(client.execution_timeout_ms()==1800000,"Expected 1800-second execution timeout")
    validate_source_manifest(client.volume.json("queue-jobs/"+SOURCE_JOB+"/diagnostic-manifest.json"))
    return client,sha


def submit(path):
    receipt_path=OUT/"job-receipt.json"
    require(not receipt_path.exists(),"Receipt exists; use resume, never resubmit")
    client,revision=preflight(path)
    job=uuid.uuid4().hex;fp=identity()
    key="queue-jobs/"+job+"/"+PACK_NAME
    client.volume.upload(key,path)
    with client.volume.client.get_object(Bucket=client.volume.bucket,Key=key)["Body"] as stream:
        b=stream.read(PACK_BYTES+1)
    require(len(b)==PACK_BYTES and hashlib.sha256(b).hexdigest()==PACK_SHA,"Remote staged fixture checksum mismatch")
    receipt=dict(client_job_id=job,source_job_id=SOURCE_JOB,source_index_sha256=SOURCE_INDEX,fixture_sha256=PACK_SHA,
        request_fingerprint=fp,revision=revision,endpoint_id=ENDPOINT,state="SUBMISSION_UNKNOWN",diagnostic=MODE)
    with receipt_path.open("x") as stream:
        json.dump(receipt,stream);stream.flush();os.fsync(stream.fileno())
    try:
        answer=client._api("POST","run",json={"input":dict(schema_version=SCHEMA_VERSION,diagnostic=MODE,
            client_job_id=job,source_job_id=SOURCE_JOB,source_index_sha256=SOURCE_INDEX,fixture_sha256=PACK_SHA),
            "policy":{"executionTimeout":1800000,"ttl":86400000}})
        q=answer["id"];require(isinstance(q,str) and re.fullmatch("[a-zA-Z0-9_-]{1,128}",q),"Invalid queue ID")
    except (httpx.HTTPError,KeyError,ValueError) as error:
        raise RuntimeError("Submission uncertain; retain receipt and use resume; do not resubmit") from error
    receipt.update(queue_id=q,state=answer.get("status","IN_QUEUE"));save_receipt(receipt_path,receipt)
    return client,receipt


def fetch(client,receipt):
    job=identifier(receipt["client_job_id"])
    require(receipt["diagnostic"]==MODE and receipt["endpoint_id"]==ENDPOINT
        and receipt["fixture_sha256"]==PACK_SHA and receipt["source_index_sha256"]==SOURCE_INDEX
        and receipt["source_job_id"]==SOURCE_JOB and receipt["request_fingerprint"]==identity(),"Receipt mismatch")
    base="queue-jobs/"+job+"/";until=time.monotonic()+3600;state=None
    while time.monotonic()<until:
        m=client.volume.json(base+"diagnostic-manifest.json")
        if m is not None:break
        status=client.volume.json(base+"status.json")
        if status and status.get("status")=="FAILED":raise RuntimeError("Diagnostic failed: "+str(status.get("error",""))[:300])
        q=receipt.get("queue_id")
        if q:
            require(re.fullmatch("[a-zA-Z0-9_-]{1,128}",q),"Invalid queue ID")
            answer=client._api("GET","status/"+q);new=answer.get("status")
            if new!=state:print("Test 17B",job,new,flush=True);state=new
            if new in ("FAILED","CANCELLED","TIMED_OUT"):raise RuntimeError("Queue terminal state "+new+"; inspect logs, do not resubmit")
            if new=="COMPLETED":
                m=client.volume.json(base+"diagnostic-manifest.json")
                require(m is not None,"Queue completed without diagnostic manifest; use resume")
                break
        time.sleep(5)
    else:raise TimeoutError("Local polling timeout; use resume")
    attempt=identifier(m["attempt_id"]);prefix=base+"attempts/"+attempt+"/cavity-test17b/"
    require(m["status"]=="diagnostic_completed" and m["diagnostic"]==MODE and m["job_id"]==job
        and m["source_job_id"]==SOURCE_JOB and m["source_index_sha256"]==SOURCE_INDEX and m["fixture_sha256"]==PACK_SHA
        and m["request_fingerprint"]==receipt["request_fingerprint"] and m["revision"]==receipt["revision"]
        and m["profile_prefix"]==prefix and m["complete"] is True,"Unexpected manifest identity")
    folder=OUT/attempt;folder.mkdir(exist_ok=True)
    save_receipt(folder/"diagnostic-manifest.json",m)
    def download(name,limit,sha,expected=None):
        require(re.fullmatch(r"[a-zA-Z0-9_-]+\.(?:json|npz)",name),"Invalid artifact name")
        with client.volume.client.get_object(Bucket=client.volume.bucket,Key=prefix+name)["Body"] as stream:b=stream.read(limit+1)
        require(len(b)<=limit and (expected is None or len(b)==expected) and hashlib.sha256(b).hexdigest()==sha,"Artifact checksum mismatch: "+name)
        (folder/name).write_bytes(b)
    download("index.json",1024**2,m["index_sha256"]);index=t1.read(folder/"index.json")
    require("report.json" in index and len(index)<=7 and sum(x["bytes"] for x in index.values())<=LIMIT,"Evidence budget exceeded")
    for name,item in index.items():
        require(name not in ("index.json","diagnostic-manifest.json","device-memory.json") and 0<=item["bytes"]<=LIMIT,"Reserved or oversized artifact")
        download(name,item["bytes"],item["sha256"],item["bytes"])
    r=t1.read(folder/"report.json")
    require(all(r[k]==m[k] for k in ("job_id","attempt_id","source_job_id","source_index_sha256","fixture_sha256","request_fingerprint","revision","complete","outcome")),"Report identity mismatch")
    memory=client.volume.json(base+"attempts/"+attempt+"/device-memory.json")
    require(memory==m["device_memory"] and memory["observed_within_budget"],"Device memory mismatch")
    save_receipt(folder/"device-memory.json",memory)
    archive=OUT/(attempt+"-test17b.zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for name in [*index,"index.json","diagnostic-manifest.json","device-memory.json"]:z.write(folder/name,name)
        z.write(OUT/"job-receipt.json","job-receipt.json")
    print("Test 17B evidence:",archive,"outcome:",m["outcome"],"complete:",m["complete"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("verify","submit","resume"))
    parser.add_argument("--fixtures",type=Path,default=Path.home()/"Downloads"/"Spatiala-Test17B-fixtures.npz")
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.action=="verify":verify(args.fixtures);return
    if args.action=="submit":client,receipt=submit(args.fixtures)
    else:
        receipt=t1.read(OUT/"job-receipt.json");require(receipt["diagnostic"]==MODE and receipt["endpoint_id"]==ENDPOINT,"Invalid receipt")
        client=connection(ENDPOINT)
    fetch(client,receipt)


if __name__=="__main__":main()
