"""Test 17B: native simplifier only on the exact prepared Test 17 fixtures."""
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

if __package__:
    from .cavity_test13 import FLAGS as PREVIOUS_FLAGS, require, ArtifactStore, publish_json, DeviceMemory, validate_cuda, SCHEMA_VERSION, fingerprint, identifier, sha256_file
    from .cavity_test8 import audit_mesh
    from .edge_audit import full_index_audit
else:
    from cavity_test13 import FLAGS as PREVIOUS_FLAGS, require, ArtifactStore, publish_json, DeviceMemory, validate_cuda, SCHEMA_VERSION, fingerprint, identifier, sha256_file
    from cavity_test8 import audit_mesh
    from edge_audit import full_index_audit

MODE="cavity-native-simplification-test17b"
FLAGS=dict(PREVIOUS_FLAGS,SPATIALA_CAVITY_TEST13="0",SPATIALA_CAVITY_TEST17B="1")
SOURCE_JOB="007f46115548429db2ed5239c009cdff"
SOURCE_ATTEMPT="e38ff3f7355942fcb8b8da202ec13179"
SOURCE_INDEX="cd8ebad6f444f56604ffe076bb41df4e386a1aa1eb1099761564c9592420bb1d"
SOURCE_PREFIX="queue-jobs/"+SOURCE_JOB+"/attempts/"+SOURCE_ATTEMPT+"/cavity-test13/"
PACK_SHA="207ae89c1e73c40a31fd1f0f35e6dfe3fe98e6a6a5cbbddae67c6b0a284b0a38"
PACK_BYTES=378604
PACK_NAME="test17b-fixtures.npz"
RATIOS=(.75,.50,.25)
MAX_STEPS=128
BASE={
    "original":(1.,14114,27744,126,145,"b1c6b588b6f1e90b8cd61eaa06c6aab688268a2df4838ef9943b180162dcf70f","8eb8dccbb964f0294b29854c2105e6be5d6a57cf170e2b3ab444273a9ed786f6","2f81b6fddc8b232907e458044ec864b232570f50fb9b112c989e13a00c549b4a"),
    "narrow":(.5,14230,28000,128,130,"d36667a8325c97a3e770a31e679542e5d4d9466ea4ba402af9a7baede2397999","ac7bb5f0b06695382bf3644b717ad3ce392e2543b3ba5e0ca2986f7973207be4","14f158ec642f6127e8074cb040cfa70cbf535284be3041959950bf28df65d5fb")
}


def identity():
    return fingerprint(PACK_SHA,dict(diagnostic=MODE,source_job_id=SOURCE_JOB,source_index_sha256=SOURCE_INDEX,ratios=RATIOS,inset=.01,max_steps=MAX_STEPS))


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def validate_source_manifest(m):
    require(isinstance(m,dict) and m.get("job_id")==SOURCE_JOB and m.get("attempt_id")==SOURCE_ATTEMPT
            and m.get("index_sha256")==SOURCE_INDEX and m.get("profile_prefix")==SOURCE_PREFIX
            and m.get("complete") is True and m.get("outcome")=="matched_dc_neighborhood_capture_completed",
            "Wrong/missing Test 13 source manifest")


def load_fixtures(path):
    path=Path(path)
    require(path.is_file() and path.stat().st_size==PACK_BYTES and sha256_file(path)==PACK_SHA,"Fixture package identity mismatch")
    out={}
    with np.load(path,allow_pickle=False) as z:
        require(set(z.files)=={label+"_"+k for label in BASE for k in ("vertices","faces","offsets")},"Unexpected fixture arrays")
        for label,(band,nv,nf,nt,nc,vh,fh,oh) in BASE.items():
            v,f,o=(z[label+"_"+k] for k in ("vertices","faces","offsets"))
            require(v.shape==(nv,3) and f.shape==(nf,3) and o.shape==(nt,3)
                    and v.dtype==np.float32 and f.dtype==o.dtype==np.int32
                    and (array_sha(v),array_sha(f),array_sha(o))==(vh,fh,oh),"Fixture array identity mismatch")
            require(np.isfinite(v).all() and np.all(f>=0) and np.all(f<nv),"Invalid fixture mesh")
            v.setflags(write=False);f.setflags(write=False);o.setflags(write=False)
            out[label]=(v,f,o)
    return out


def closed_links(f,nv):
    """For closed edge-manifold meshes, each vertex must have one cyclic face-corner fan."""
    flat=f.ravel()
    n=len(flat)
    corner=np.arange(n,dtype=np.int32)
    nxt=corner.reshape(-1,3)[:,[1,2,0]].ravel()
    a,b=flat,flat[nxt]
    code=(np.minimum(a,b).astype(np.uint64)<<np.uint64(32))|np.maximum(a,b).astype(np.uint64)
    order=np.argsort(code); key=code[order]
    require(n%2==0 and np.array_equal(key[::2],key[1::2])
            and np.all(key[1:-1:2]!=key[2::2]),"Closed two-incident edge precondition failed")
    first,second=order[::2],order[1::2]
    same=flat[first]==flat[second]
    u=np.concatenate((first,nxt[first]))
    v=np.concatenate((np.where(same,second,nxt[second]),np.where(same,nxt[second],second)))
    require(np.array_equal(flat[u],flat[v]),"Corner graph mismatch")
    degree=np.bincount(np.concatenate((u,v)),minlength=n)
    require(np.all(degree==2),"Closed corner link not degree two")
    graph=coo_matrix((np.ones(len(u),np.uint8),(u,v)),shape=(n,n)).tocsr()
    nc,lab=connected_components(graph,directed=False)
    reps=np.full(nc,n,np.int32);np.minimum.at(reps,lab,corner)
    fans=np.bincount(flat[reps],minlength=nv)
    return dict(unused_vertices=int(np.sum(fans==0)),invalid_interior_links=int(np.sum(fans>1)),max_fans=int(fans.max(initial=0)))


def component_signature(v,f,offsets,band):
    """Original Test 17 fixture boxes, Euler characteristic and signed volume."""
    n=len(v);a=f.ravel();b=np.roll(f,-1,axis=1).ravel()
    graph=coo_matrix((np.ones(len(a),np.uint8),(a,b)),shape=(n,n)).tocsr()
    nc,lab=connected_components(graph,directed=False)
    nv=np.bincount(lab,minlength=nc);fl=lab[f[:,0]]
    require(np.all(lab[f]==fl[:,None]),"Component mapping mismatch")
    nf=np.bincount(fl,minlength=nc);chi=nv-3*nf//2+nf
    w=v.astype(np.float64)*(1536/((1536+3*band)/1536))+768.
    slot=np.floor((w-680.+1e-4)/8).astype(np.int32)
    tile=slot[:,0]+16*slot[:,1]+256*slot[:,2]
    valid=(tile>=0)&(tile<len(offsets));safe=np.clip(tile,0,len(offsets)-1)
    valid &= np.all(w>=offsets[safe]-1e-4,axis=1)&np.all(w<=offsets[safe]+4+1e-4,axis=1)
    if not valid.all():return dict(valid_fixture_boxes=False,components=int(nc),per_fixture=[])
    lo=np.full(nc,len(offsets),np.int32);hi=np.full(nc,-1,np.int32)
    np.minimum.at(lo,lab,tile);np.maximum.at(hi,lab,tile)
    if np.any(lo!=hi):return dict(valid_fixture_boxes=False,components=int(nc),per_fixture=[])
    tri=w[f]-offsets[tile[f[:,0]],None,:]
    volumes=np.bincount(fl,weights=np.einsum("ij,ij->i",tri[:,0],np.cross(tri[:,1],tri[:,2]))/6,minlength=nc)
    result=[[] for _ in offsets]
    for i,k in enumerate(lo):
        result[int(k)].append(dict(euler=int(chi[i]),orientation=int(np.sign(volumes[i])),volume_voxel3=float(volumes[i]),faces=int(nf[i])))
    for row in result:row.sort(key=lambda x:(x["euler"],x["orientation"],x["volume_voxel3"]))
    return dict(valid_fixture_boxes=True,components=int(nc),per_fixture=result)


def signature_key(s):
    return [[(x["euler"],x["orientation"]) for x in row] for row in s["per_fixture"]]


def quality(v,f,band):
    a,b,c=(v[f].astype(np.float64)*(1536/((1536+3*band)/1536))).transpose(1,0,2)
    ab=b-a;bc=c-b;ca=a-c
    lens=np.stack([np.linalg.norm(x,axis=1) for x in (ab,bc,ca)],axis=1)
    double=np.linalg.norm(np.cross(ab,-ca),axis=1)
    angles=np.degrees(np.stack([np.arctan2(double,np.einsum("ij,ij->i",x,y)) for x,y in ((ab,-ca),(bc,-ab),(ca,-bc))],axis=1).min(axis=1))
    den=(lens*lens).sum(axis=1)
    shape=np.divide(2*np.sqrt(3)*double,den,out=np.zeros_like(double),where=den>0)
    def dist(x):return {k:float(y) for k,y in zip(("min","p0.1","p1","p5","median","p95","max"),np.percentile(x,[0,.1,1,5,50,95,100]))}
    return dict(faces=len(f),min_angle_degrees=dist(angles),mean_ratio_quality=dist(shape),area_voxel2=dist(double/2),shortest_edge_voxel=dist(lens.min(axis=1)),angle_below_0_1deg=int((angles<.1).sum()),angle_below_1deg=int((angles<1).sum()),angle_below_5deg=int((angles<5).sum()),quality_below_0_01=int((shape<.01).sum()),area_below_1e_8_voxel2=int((double/2<1e-8).sum()))


def topology(v,f,offsets,band):
    a=audit_mesh(v,f);ind=full_index_audit(v,f)
    for k in ("boundary_edges","nonmanifold_edges","winding_conflicts","zero_area_faces"):
        require(a["index"][k]==ind[k],"Independent topology audit mismatch")
    bad_keys=("boundary_edges","nonmanifold_edges","winding_conflicts","zero_area_faces","duplicate_index_faces")
    gates={k:all(a[k][x]==0 for x in bad_keys) for k in ("index","welded")}
    links=sig=None
    if all(gates.values()) and a["coincident_vertices"]==0 and ind["repeated_index_faces"]==0:
        links=closed_links(f,len(v));sig=component_signature(v,f,offsets,band)
    ok=bool(links is not None and links["unused_vertices"]==links["invalid_interior_links"]==0
            and sig["valid_fixture_boxes"] and all(row and all(x["orientation"]!=0 for x in row) for row in sig["per_fixture"]))
    return dict(audit=a,independent_index_audit=ind,links=links,signature=sig,quality=quality(v,f,band),closed_topology_passed=ok)


def native_schedule(native,target,step_limit=MAX_STEPS):
    count=int(native.num_faces());thresh=1e-8;records=[]
    require(count>0 and target>0 and step_limit>0,"Invalid simplification schedule")
    while count>target and len(records)<step_limit:
        nv,nf=map(int,native.simplify_step(1e-2,1e-3,thresh,False))
        require(0<=nf<=count and nv>=0,"Unexpected native step counts")
        records.append(dict(step=len(records)+1,before_faces=count,faces=nf,vertices=nv,threshold=thresh))
        if nf<=target:count=nf;break
        if (count-nf)/count<1e-2:thresh*=10
        require(np.isfinite(thresh),"Invalid simplifier threshold")
        count=nf
    return dict(records=records,reached=bool(0<count<=target),empty=count==0,final_faces=count,step_limit=step_limit)


def samples(v,f):
    return np.ascontiguousarray(np.concatenate((v,v[f].mean(axis=1))),np.float32)


def distances(torch,cumesh,a_v,a_f,b_v,b_f,band):
    def one(v,f,query):
        av=torch.tensor(v,device="cuda:0");af=torch.tensor(f,device="cuda:0");tree=cumesh.cuBVH(av,af)
        dist=[]
        for start in range(0,len(query),65536):
            d=tree.unsigned_distance(torch.as_tensor(query[start:start+65536],device="cuda:0"))[0]
            dist.append(d.detach().cpu().numpy().reshape(-1))
        d=np.concatenate(dist).astype(np.float64)*(1536/((1536+3*band)/1536))
        require(np.isfinite(d).all() and np.all(d>=0),"Invalid distance samples")
        return dict(samples=len(d),median_voxel=float(np.median(d)),p95_voxel=float(np.percentile(d,95)),max_voxel=float(d.max()))
    return dict(before_to_after=one(b_v,b_f,samples(a_v,a_f)),after_to_before=one(a_v,a_f,samples(b_v,b_f)))


def execute(fixtures,out,monitor):
    import torch,cumesh,inspect,platform
    from importlib.metadata import version,PackageNotFoundError
    try:ver=version("cumesh")
    except PackageNotFoundError:ver="unknown"
    path=Path(inspect.getsourcefile(cumesh.CuMesh.simplify))
    runtime=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
        cumesh=ver,cumesh_simplify_source_sha256=sha256_file(path),python=platform.python_version(),numpy=np.__version__)
    variants={}
    for label,(v,f,offsets) in fixtures.items():
        band,_,_,_,expected_components,*_=BASE[label]
        monitor.mark(label+"_baseline")
        baseline=topology(v,f,offsets,band)
        require(baseline["closed_topology_passed"] and baseline["signature"]["components"]==expected_components
                and all(x["orientation"]==1 for row in baseline["signature"]["per_fixture"] for x in row),
                "Closed fixture baseline failed")
        before=baseline["signature"]
        row=dict(vertices=len(v),faces=len(f),vertex_sha256=array_sha(v),face_sha256=array_sha(f),baseline=baseline,native_variants={})
        variants[label]=row
        for ratio in RATIOS:
            name=label+"-"+str(int(ratio*100))
            monitor.mark(name+"_simplify")
            cm=cumesh.CuMesh();a=torch.tensor(v,device="cuda:0");b=torch.tensor(f,device="cuda:0");cm.init(a,b)
            iv,iff=cm.read()
            require(np.array_equal(iv.cpu().numpy(),v) and np.array_equal(iff.cpu().numpy(),f),"Native initialization changed input")
            del iv,iff,a,b
            target=max(4,int(len(f)*ratio))
            torch.cuda.synchronize();start=time.monotonic()
            schedule=native_schedule(cm.cu_mesh,target)
            torch.cuda.synchronize();seconds=time.monotonic()-start
            if schedule["empty"]:
                row["native_variants"][str(ratio)]=dict(target=target,actual_faces=0,target_reached=False,schedule=schedule,seconds=seconds,topology_passed=False,outcome="empty_native_output")
                del cm;torch.cuda.empty_cache();continue
            av,af=cm.read();av=av.detach().cpu().numpy().copy();af=af.detach().cpu().numpy().copy();del cm
            require(av.dtype==np.float32 and af.dtype==np.int32 and len(af)==schedule["final_faces"],"Unexpected native output")
            monitor.mark(name+"_audit")
            result=topology(av,af,offsets,band);sig=result["signature"]
            same=bool(sig is not None and sig["valid_fixture_boxes"] and signature_key(sig)==signature_key(before))
            result.update(target=target,actual_faces=len(af),target_reached=schedule["reached"],seconds=seconds,schedule=schedule,
                per_fixture_topology_preserved=same,vertex_sha256=array_sha(av),face_sha256=array_sha(af))
            result["sampled_distance"]=distances(torch,cumesh,v,f,av,af,band)
            result["topology_passed"]=bool(result["closed_topology_passed"] and same and schedule["reached"])
            row["native_variants"][str(ratio)]=result
            np.savez_compressed(out/(name+".npz"),vertices=av,faces=af,offsets=offsets)
            print("Test 17B",label,ratio,"faces",len(af),"topology passed",result["topology_passed"],flush=True)
            del av,af;torch.cuda.empty_cache()
        require(array_sha(v)==row["vertex_sha256"] and array_sha(f)==row["face_sha256"],"Immutable fixture changed")
    return runtime,variants


def run(worker,event,body):
    require(set(body)=={"schema_version","diagnostic","client_job_id","source_job_id","source_index_sha256","fixture_sha256"}
        and type(body["schema_version"]) is int and body["schema_version"]==SCHEMA_VERSION and body["diagnostic"]==MODE
        and body["source_job_id"]==SOURCE_JOB and body["source_index_sha256"]==SOURCE_INDEX and body["fixture_sha256"]==PACK_SHA,
        "Invalid Test 17B request")
    require(all(os.getenv(k)==v for k,v in FLAGS.items()),"Test 17B endpoint flag mismatch")
    job=identifier(body["client_job_id"]);fp=identity()
    require(job!=SOURCE_JOB,"Source/target job overlap")
    with worker.lock:
        store=worker.store or ArtifactStore(quota_bytes=int(os.environ["SPATIALA_VOLUME_QUOTA_BYTES"]))
        src=store.job(SOURCE_JOB);validate_source_manifest(json.loads((src/"diagnostic-manifest.json").read_text()))
        require(sha256_file(store.root/SOURCE_PREFIX/"index.json")==SOURCE_INDEX,"Source index changed")
        dest=store.job(job)/"diagnostic-manifest.json"
        if dest.exists():
            result=json.loads(dest.read_text());require(result["request_fingerprint"]==fp,"Existing Test 17B identity mismatch");return result
        fixtures=load_fixtures(store.job(job)/PACK_NAME)
        require(worker.engine is None,"Use a fresh isolated worker without model weights")
        store.headroom(minimum=2*1024**3+32*1024**2)
        with store.claim(job,fp,event.get("id")) as (attempt,directory):
            import torch
            policy=validate_cuda(torch,"1536_cascade")
            require("6000 ada" in policy["name"].lower(),"Expected RTX 6000 Ada")
            monitor=DeviceMemory(directory/"device-memory.json",torch.cuda,budget_bytes=policy["budget_bytes"])
            start=time.monotonic();out=directory/"cavity-test17b";out.mkdir()
            try:
                with monitor:
                    with torch.no_grad():runtime,variants=execute(fixtures,out,monitor)
                report=dict(job_id=job,attempt_id=attempt,source_job_id=SOURCE_JOB,source_index_sha256=SOURCE_INDEX,
                    fixture_sha256=PACK_SHA,request_fingerprint=fp,revision=os.getenv("SPATIALA_REVISION","unknown"),
                    runtime=runtime,variants=variants,inset=.01,ratios=RATIOS,seconds=time.monotonic()-start,
                    outcome="matched_native_simplification_completed",complete=True,
                    limitations=["Exact Test 17 fixtures with synthetic positive surroundings, not the complete motherboard.",
                    "Relative targets on small disconnected surfaces; no production 2M target or model inference.",
                    "Signature equality is not full component correspondence; post-simplification collision freedom remains unverified.",
                    "Distances use vertex and centroid samples, not a continuous Hausdorff certificate."])
                publish_json(out/"report.json",report)
                index={p.name:dict(bytes=p.stat().st_size,sha256=sha256_file(p)) for p in sorted(out.iterdir())}
                require(sum(x["bytes"] for x in index.values())<=32*1024**2,"Evidence budget exceeded")
                publish_json(out/"index.json",index);store.headroom()
                result=dict(schema_version=SCHEMA_VERSION,status="diagnostic_completed",diagnostic=MODE,
                    outcome=report["outcome"],complete=True,job_id=job,attempt_id=attempt,source_job_id=SOURCE_JOB,
                    source_index_sha256=SOURCE_INDEX,fixture_sha256=PACK_SHA,request_fingerprint=fp,revision=report["revision"],
                    profile_prefix=out.relative_to(store.root).as_posix()+"/",index_sha256=sha256_file(out/"index.json"),
                    seconds=report["seconds"],device_memory=monitor.report)
                publish_json(dest,result);return result
            except Exception as error:
                publish_json(store.job(job)/"status.json",dict(status="FAILED",job_id=job,attempt_id=attempt,request_fingerprint=fp,error=str(error)[:2000]))
                raise
