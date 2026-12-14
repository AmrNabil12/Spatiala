"""Bounded full-mesh indexed edge incidence audit, no topology mutations."""
import numpy as np

FACE_LIMIT = 60_000_000
BATCH = 262144


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _host(value, dtype=None):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(value, dtype=dtype)


def summarize_sorted_edges(codes, batch=BATCH):
    """Consume sorted uint64 edge+direction codes without a full-size group array."""
    _require(batch > 0 and codes.dtype == np.uint64 and codes.ndim == 1, "Invalid edge scan")
    out = dict(unique_index_edges=0,boundary_edges=0,nonmanifold_edges=0,
               winding_conflicts=0,max_edge_incidence=0,incidence_histogram={str(i):0 for i in range(1,9)})
    out["incidence_histogram"]["9+"]=0
    start=0
    while start < len(codes):
        stop=min(start+batch,len(codes))
        if stop < len(codes):
            key=int(codes[stop])>>1
            if int(codes[stop-1])>>1 == key:
                stop=int(np.searchsorted(codes,np.uint64(key<<1),side="left"))
                if stop==start:
                    stop=int(np.searchsorted(codes,np.uint64((key<<1)|1),side="right"))
                    counts=np.array([stop-start],dtype=np.int64)
                    first=codes[start:start+1]
                    last=codes[stop-1:stop]
                else:
                    counts=None
            else:
                counts=None
        else:
            counts=None
        if counts is None:
            block=codes[start:stop]
            keys=block>>np.uint64(1)
            starts=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1]
            ends=np.r_[starts[1:],len(block)]
            counts=ends-starts
            first=block[starts]
            last=block[ends-1]
        out["unique_index_edges"]+=len(counts)
        out["boundary_edges"]+=int(np.sum(counts==1))
        out["nonmanifold_edges"]+=int(np.sum(counts>2))
        out["winding_conflicts"]+=int(np.sum((counts==2)&((first&np.uint64(1))==(last&np.uint64(1)))))
        out["max_edge_incidence"]=max(out["max_edge_incidence"],int(counts.max()))
        hist=np.bincount(np.minimum(counts,9),minlength=10)
        for i in range(1,10):
            out["incidence_histogram"][str(i) if i<9 else "9+"]+=int(hist[i])
        start=stop
    return out


def full_index_audit(vertices,faces,batch=BATCH):
    """Stream faces; one 24-byte/face sort buffer, one FP32 host vertex copy.

    Reports edge incidence and exact zero-area faces, not duplicate face counts,
    exact-coordinate welding, vertex links, or triangle self-intersections.
    """
    _require(batch>0 and 0<len(faces)<=FACE_LIMIT and 0<len(vertices)<2**31 and
             len(vertices.shape)==len(faces.shape)==2 and vertices.shape[1]==faces.shape[1]==3,
             "Invalid/oversized full mesh")
    v=_host(vertices,np.float32)
    _require(np.isfinite(v).all(),"Nonfinite vertex")
    n=len(faces)
    codes=np.empty(3*n,np.uint64)
    zero=repeated=0
    for start in range(0,n,batch):
        f=_host(faces[start:start+batch])
        _require(np.issubdtype(f.dtype,np.integer) and np.all(f>=0) and np.all(f<len(v)),"Invalid face index")
        end=start+len(f)
        for i,(a,b) in enumerate(((0,1),(1,2),(2,0))):
            x,y=f[:,a],f[:,b]
            lo,hi=np.minimum(x,y).astype(np.uint64),np.maximum(x,y).astype(np.uint64)
            codes[i*n+start:i*n+end]=(lo<<np.uint64(33))|(hi<<np.uint64(1))|(x>y)
        repeated+=int(np.sum((f[:,0]==f[:,1])|(f[:,1]==f[:,2])|(f[:,2]==f[:,0])))
        a,b,c=v[f].astype(np.float64).transpose(1,0,2)
        zero+=int(np.sum(np.all(np.cross(b-a,c-a)==0,axis=1)))
    codes.sort(kind="quicksort")
    result=summarize_sorted_edges(codes,batch)
    result.update(vertices=len(v),faces=n,zero_area_faces=zero,repeated_index_faces=repeated,
                  edge_sort_buffer_bytes=codes.nbytes,vertex_host_bytes=v.nbytes)
    return result
