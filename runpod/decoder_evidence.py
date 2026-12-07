"""Bounded host-only checkpoints and sampled numerical evidence.

The production decoder and CUDA kernels are not replaced. Diagnostic jobs
copy actual tensors to the CPU, and write typed arrays with SHA256 manifests.
"""
from __future__ import annotations
import hashlib
import json
import logging
from pathlib import Path
import tempfile
import weakref
import numpy as np

if __package__:
    from .geometry_depth import CAMERA, projection
else:
    from geometry_depth import CAMERA, projection

LOG = logging.getLogger(__name__)
BATCH = 262144
MAX_BYTES = 1024**3
MAX_ARRAY_BYTES = 1024**3


def host(x):
    return x.detach().cpu().contiguous().numpy() if hasattr(x, "detach") else np.ascontiguousarray(x)


def digest(x):
    h = hashlib.sha256()
    for start in range(0,len(x),BATCH):
        h.update(memoryview(host(x[start:start+BATCH])).cast("B"))
    return h.hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024**2),b""):
            h.update(block)
    return h.hexdigest()


def read_rows(x, ids):
    """Gather on CPU from short contiguous D2H slices, not GPU index_select."""
    ids=np.asarray(ids,dtype=np.int64)
    unique,inverse=np.unique(ids,return_inverse=True)
    if not len(unique):
        return host(x[:0])
    if unique[0]<0 or unique[-1]>=len(x):
        raise ValueError("Invalid sample row")
    out=[]; i=0
    while i<len(unique):
        j=i+1
        while j<len(unique) and unique[j]-unique[i]<64:
            j+=1
        start=int(unique[i]); end=int(unique[j-1])+1
        out.append(host(x[start:end])[unique[i:j]-start])
        i=j
    return np.concatenate(out,axis=0)[inverse]


def select_rows(coords, grid):
    """Six spatial targets in skull region, six deterministic controls."""
    n=len(coords)
    if not n or grid<=0:
        raise ValueError("Invalid sparse input")
    matrix=projection("upstream")
    cx,cy=CAMERA["roi_center"];rx,ry=CAMERA["roi_radii"]
    targets=np.array([[cx+dx*rx,cy+dy*ry,z] for dx,dy,z in
                       [(-.55,-.5,3.4),(.55,-.5,3.4),(-.55,.5,3.4),(.55,.5,3.4),(0,0,3.4),(0,0,3.7)]])
    best=np.full(6,np.inf); ids=np.zeros(6,np.int64); sha=hashlib.sha256()
    for start in range(0,n,BATCH):
        c=host(coords[start:start+BATCH])
        sha.update(memoryview(c).cast("B"))
        p=(c[:,1:].astype(np.float64)+.5)/grid-.5
        q=p@matrix[:,:3].T+matrix[:,3]
        for j,t in enumerate(targets):
            score=((q[:,0]-t[0])/rx)**2+((q[:,1]-t[1])/ry)**2+((q[:,2]-t[2])/.12)**2
            i=int(score.argmin())
            if score[i]<best[j]: best[j],ids[j]=score[i],start+i
    controls=np.linspace(0,n-1,min(6,n),dtype=np.int64)
    return np.unique(np.concatenate((ids,controls))),sha.hexdigest()


def children(coords, logits):
    """Original C2S ordering, x-fastest child index, strict >0 threshold."""
    if coords.shape!=(len(logits),4) or logits.shape[1:]!=(8,):
        raise ValueError("Unexpected subdivision field")
    parent,idx=np.nonzero(logits>0)
    out=coords[parent].copy()
    out[:,1:]*=2
    for i in range(3):
        out[:,i+1]+=(idx//(2**i)%2).astype(out.dtype)
    return out


class Evidence:
    def __init__(self, directory, params):
        self.root=Path(directory)/"decoder-evidence"
        self.root.mkdir(parents=True,exist_ok=False)
        self.bytes=0; self.entries=[]; self.params=params
        self.resolution=None; self.counter=0; self.norm_count=0
        self.row_cache={}; self.offload=None; self.conv_count=0
        self.flush()

    def flush(self):
        target=self.root/"index.json"
        tmp=target.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(schema=1,params=self.params,decoded_resolution=self.resolution,
            bytes=self.bytes,cap_bytes=MAX_BYTES,entries=self.entries),indent=2,allow_nan=False))
        tmp.replace(target)

    def save(self,name,arrays,**meta):
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in name):
            raise ValueError("Invalid evidence filename")
        if any(int(getattr(v,"nbytes",0))>MAX_ARRAY_BYTES for v in arrays.values()):
            raise ValueError("Evidence array exceeds individual cap")
        data={k:host(v) for k,v in arrays.items()}
        if any(v.dtype.hasobject or v.nbytes>MAX_ARRAY_BYTES for v in data.values()):
            raise ValueError("Unsupported evidence array")
        path=self.root/(name+".npz"); tmp=self.root/(name+".tmp")
        if path.exists(): raise ValueError("Duplicate evidence name "+name)
        try:
            with tmp.open("wb") as stream:
                np.savez_compressed(stream,**data)
            size=tmp.stat().st_size
            if self.bytes+size>MAX_BYTES:
                raise ValueError("Evidence exceeds 1 GiB cap; refusing silent truncation")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        self.bytes+=size
        self.entries.append(dict(name=name,file=path.name,bytes=size,sha256=file_hash(path),
            arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in data.items()},**meta))
        self.flush()
        LOG.info("Decoder evidence captured: %s (%d bytes)",name,size)

    def sparse(self,name,x,**meta):
        self.save(name,dict(coords=x.coords,feats=x.feats),**meta)

    def record(self,name,**meta):
        self.entries.append(dict(name=name,**meta))
        self.flush()

    def checkpoint(self,label,value):
        if label=="1.preprocess":
            self.save("processed-image",dict(pixels=np.asarray(value)),mode=value.mode)
        elif label=="2.condition":
            n=sum(e["name"].startswith("conditioning-") for e in self.entries)
            self.save("conditioning-"+str(n),{k:v for k,v in value.items() if hasattr(v,"shape")})
        elif label=="3.sparse_structure":
            self.save("sparse-structure",dict(coords=value))
        elif label=="5.decoder_upsample":
            self.save("cascade-upsample-coords",dict(coords=value))
        elif label=="cascade_result":
            slat,res=value
            self.resolution=int(res)
            self.sparse("shape-latent",slat,resolution=int(res))
        elif label=="7.texture":
            self.sparse("texture-latent",value)

    def subdivision(self,phase,level,out):
        child,sub=out
        self.save(f"{phase}-subdivision-{level}",dict(coords=sub.coords,logits=sub.feats),
                  level=level,phase=phase,child_rows=len(child.coords),child_sha256=digest(child.coords))
        # Save actual last child ordering for the independent coordinate audit.
        if level==3 and phase=="shape":
            self.save("shape-final-coords",dict(coords=child.coords))

    def final_field(self,x):
        grid=self.resolution; matrix=projection("upstream")
        cx,cy=CAMERA["roi_center"];rx,ry=CAMERA["roi_radii"]
        rows=[]; coords=[]; feats=[]; total=0
        for start in range(0,len(x.coords),BATCH):
            c=host(x.coords[start:start+BATCH])
            p=c[:,1:].astype(np.float64)/grid-.5
            q=p@matrix[:2,:3].T+matrix[:2,3]
            keep=(np.abs(q[:,0]-cx)<=rx+32)&(np.abs(q[:,1]-cy)<=ry+32)
            if keep.any():
                total+=int(keep.sum())
                if total>1500000: raise ValueError("Raw field ROI row cap exceeded")
                rows.append(np.flatnonzero(keep)+start); coords.append(c[keep])
                feats.append(host(x.feats[start:start+len(c)])[keep])
        if not rows: raise ValueError("No raw field ROI rows")
        self.save("raw-seven-channel-roi",dict(row_ids=np.concatenate(rows),coords=np.concatenate(coords),
                  logits=np.concatenate(feats)),coord_sha256=digest(x.coords),resolution=grid)

    def conv(self,phase,level,args,result,block):
        feats,coords,shape,weight,bias,_,dilation=args
        output,cache=result
        grid=(32 if phase=="cascade" else self.resolution//16)*(2**level)
        key=id(coords)
        cached=self.row_cache.get(key)
        if cached is None or cached[0]() is not coords:
            rows,sha=select_rows(coords,grid)
            self.row_cache={k:v for k,v in self.row_cache.items() if v[0]() is not None}
            self.row_cache[key]=(weakref.ref(coords),rows,sha)
        else:
            _,rows,sha=cached
        mapping=read_rows(cache.neighbor_map,rows).astype(np.int64)
        mapping[mapping==0xffffffff]=-1
        if np.any(mapping < -1) or np.any(mapping>=len(coords)):
            raise ValueError("Native neighbor index out of bounds")
        ids=np.unique(mapping[mapping>=0])
        columns=np.unique(np.linspace(0,weight.shape[0]-1,min(8,weight.shape[0]),dtype=np.int64))
        self.counter+=1
        self.save(f"conv-{self.counter:03d}",dict(rows=rows,coords=read_rows(coords,rows),
            neighbor_map=mapping,input_ids=ids,input_coords=read_rows(coords,ids),input_feats=read_rows(feats,ids),
            weight=read_rows(weight,columns),bias=read_rows(bias,columns) if bias is not None else np.zeros(len(columns),np.float32),
            output=read_rows(output,rows)[:,columns],output_channels=columns,
            spatial_shape=np.asarray(shape[-3:]),dilation=np.asarray(dilation)),
            phase=phase,level=level,grid=grid,block=block,coord_sha256=sha,source_rows=len(coords),
            input_dtype=str(feats.dtype),weight_dtype=str(weight.dtype))
        self.conv_count+=1

    def norm(self,phase,name,mod,args,result):
        if len(args)!=1 or len(args[0].shape)!=2 or args[0].shape!=result.shape:
            raise ValueError("Unexpected normalization shape")
        x=args[0]; rows=np.linspace(0,len(x)-1,min(12,len(x)),dtype=np.int64)
        self.norm_count+=1
        arrays=dict(input=read_rows(x,rows),output=read_rows(result,rows))
        if mod.weight is not None: arrays["weight"]=mod.weight
        if mod.bias is not None: arrays["bias"]=mod.bias
        self.save(f"norm-{self.norm_count:03d}",arrays,phase=phase,module=name,eps=float(mod.eps))

    def residual_offload(self,host_value,device):
        if device is not None:
            self.offload=(digest(host_value.feats),len(host_value.feats))

    def residual_restore(self,value,device):
        if device is not None:
            expected=self.offload; actual=(digest(value.feats),len(value.feats))
            self.record("residual-round-trip",match=expected==actual,
                        host_sha256=expected[0] if expected else None,restored_sha256=actual[0],rows=actual[1])
            self.offload=None


def verify_index(root):
    root=Path(root).resolve()
    index=json.loads((root/"index.json").read_text())
    if index.get("schema")!=1 or index["bytes"]>MAX_BYTES:
        raise ValueError("Unsupported evidence index")
    total=0
    for item in index["entries"]:
        if "file" in item:
            path=(root/item["file"]).resolve()
            if path.parent!=root or path.stat().st_size!=item["bytes"] or file_hash(path)!=item["sha256"]:
                raise ValueError("Corrupt evidence "+item["name"])
            total+=item["bytes"]
    if total!=index["bytes"]: raise ValueError("Evidence size mismatch")
    return index


def convolution_reference(data):
    """Independent float64 convolution over captured native neighborhood."""
    mapping=data["neighbor_map"]; ids=data["input_ids"]; feats=data["input_feats"]
    w=data["weight"].reshape(len(data["weight"]),mapping.shape[1],feats.shape[1])
    dense=np.zeros((*mapping.shape,feats.shape[1]),np.float64)
    valid=mapping>=0; pos=np.searchsorted(ids,mapping[valid])
    if np.any(pos>=len(ids)) or not np.array_equal(ids[pos],mapping[valid]):
        raise ValueError("Incomplete neighbor features")
    dense[valid]=feats[pos]
    ref=np.einsum("rki,oki->ro",dense,w.astype(np.float64))+data["bias"]
    actual=data["output"].astype(np.float64); rounded=ref.astype(data["output"].dtype).astype(np.float64)
    offsets=np.stack(np.meshgrid(*[np.arange(-(k//2),k//2+1)*d for k,d in
                zip(data["weight"].shape[1:4],data["dilation"])],indexing="ij"),axis=-1).reshape(-1,3)
    q=np.repeat(data["coords"][:,None,:],len(offsets),axis=1); q[:,:,1:]+=offsets
    wrong=int(np.count_nonzero(np.any(q[valid]!=data["input_coords"][pos],axis=1)))
    return dict(max_abs=float(np.max(np.abs(actual-ref))),max_abs_vs_rounded=float(np.max(np.abs(actual-rounded))),
                rms=float(np.sqrt(np.mean((actual-ref)**2))),wrong_present_neighbors=wrong,
                output_values=actual.size),q


def analyze(root):
    """Verify hashes, C2S ancestry, sampled native conv mapping and arithmetic."""
    root=Path(root); index=verify_index(root); entries=index["entries"]
    def load(e):
        with np.load(root/e["file"],allow_pickle=False) as z:
            return {k:z[k] for k in z.files}
    reports=[]; coord_sources={}
    for e in entries:
        if "-subdivision-" in e["name"]:
            d=load(e); coord_sources[digest(d["coords"])]=e
            h=hashlib.sha256(); n=0
            for start in range(0,len(d["coords"]),BATCH):
                child=children(d["coords"][start:start+BATCH],d["logits"][start:start+BATCH])
                h.update(memoryview(child).cast("B"));n+=len(child)
            reports.append(dict(name=e["name"],expected_children=n,actual_children=e["child_rows"],
                                ordered_children_match=h.hexdigest()==e["child_sha256"]))
        elif e["name"] in ("shape-final-coords","cascade-upsample-coords","shape-latent","cascade-low-latent"):
            d=load(e); coord_sources[digest(d["coords"])]=e
        elif e["name"].startswith("norm-"):
            d=load(e); x=d["input"].astype(np.float64)
            ref=(x-x.mean(axis=1,keepdims=True))/np.sqrt(x.var(axis=1,keepdims=True)+e["eps"])
            ref=ref*d.get("weight",1)+d.get("bias",0)
            reports.append(dict(name=e["name"],phase=e["phase"],
                max_abs=float(np.max(np.abs(ref-d["output"])))))
        elif e["name"]=="residual-round-trip":
            reports.append(e)
    # Group sample queries by exact coordinate hash, not merely row count.
    grouped={}
    for e in entries:
        if e["name"].startswith("conv-"):
            d=load(e); report,q=convolution_reference(d)
            report.update(name=e["name"],phase=e["phase"],level=e["level"],block=e.get("block"))
            reports.append(report)
            grouped.setdefault(e["coord_sha256"],[]).append((report,q,d["neighbor_map"],d["spatial_shape"]))
    for sha,group in grouped.items():
        source=coord_sources.get(sha)
        if source is None:
            for report,_,_,_ in group: report["full_neighbor_check"]="coordinate checkpoint not matched"
            continue
        coords=load(source)["coords"]
        query=np.concatenate([q.reshape(-1,4) for _,q,_,_ in group],axis=0)
        base=int(coords[:,1:].max())+5
        def key(c):
            c=c.astype(np.int64)
            return ((c[:,0]*base+c[:,1])*base+c[:,2])*base+c[:,3]
        valid=(query[:,1:]>=0).all(axis=1)&(query[:,1:]<base).all(axis=1)&(query[:,0]>=0)
        unique,inv=np.unique(key(query[valid]),return_inverse=True)
        found=np.full(len(unique),-1,np.int64)
        for start in range(0,len(coords),BATCH):
            if not len(unique): break
            k=key(coords[start:start+BATCH]); pos=np.searchsorted(unique,k)
            ok=(pos<len(unique))&(unique[np.minimum(pos,len(unique)-1)]==k)
            found[pos[ok]]=np.flatnonzero(ok)+start
        result=np.full(len(query),-1,np.int64);result[valid]=found[inv]
        i=0
        for report,q,m,shape in group:
            n=m.size; expected=result[i:i+n].reshape(m.shape);i+=n
            outside=((q[:,:,1:]<0)|(q[:,:,1:]>=shape)).any(axis=2)
            expected[outside]=-1
            report["full_neighbor_mismatches"]=int(np.count_nonzero(expected!=m))
    return dict(entries=len(entries),reports=reports)


def smoke_test():
    c=np.array([[0,1,1,1]],np.int32)
    l=np.array([[1,-1,1,-1,1,-1,1,-1]],np.float16)
    expected=np.array([[0,2,2,2],[0,2,3,2],[0,2,2,3],[0,2,3,3]],np.int32)
    np.testing.assert_array_equal(children(c,l),expected)
    rows,sha=select_rows(c,32)
    assert rows.tolist()==[0] and sha==digest(c)
    np.testing.assert_array_equal(read_rows(np.arange(100),[99,2,2,0]),[99,2,2,0])
    with tempfile.TemporaryDirectory() as root:
        e=Evidence(root,{})
        e.save("shape-subdivision-0",dict(coords=c,logits=l),child_rows=4,child_sha256=digest(expected))
        e.save("shape-final-coords",dict(coords=expected))
        report=analyze(e.root)
        assert report["reports"][0]["ordered_children_match"]
    return True


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=json.dumps(analyze(args.directory),indent=2)
    if args.output: args.output.write_text(result)
    else: print(result)
