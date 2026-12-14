"""Read-only attribution of native dual-contouring edges to shared grid faces."""
import sys
import numpy as np

FACE_LIMIT=60_000_000
DEFECT_LIMIT=1_500_000
BATCH=262144
SPLITS=((0,1,2,0,2,3),(0,2,1,0,3,2),(0,1,3,3,1,2),(0,3,1,3,2,1))


def require(ok,message):
    if not ok:
        raise ValueError(message)


def host(a):
    if hasattr(a,"detach"):
        a=a.detach().cpu().numpy()
    return np.ascontiguousarray(a)


def edge_key(a,b):
    return (np.minimum(a,b).astype(np.uint64)<<np.uint64(32))|np.maximum(a,b).astype(np.uint64)


def edge_pairs(keys):
    return np.column_stack((keys>>np.uint64(32),keys&np.uint64(0xffffffff))).astype(np.int32)


def edge_evidence(faces,nv,batch=BATCH):
    """All nonmanifold edges; deterministic regular-edge subsample; full incidence histogram."""
    n=len(faces)
    require(0<n<=FACE_LIMIT and 0<nv<2**31 and batch>0,"Invalid mesh limit")
    require(len(faces.shape)==2 and faces.shape[1]==3,"Invalid face shape")
    codes=np.empty(3*n,np.uint64)
    for start in range(0,n,batch):
        f=host(faces[start:start+batch])
        require(np.issubdtype(f.dtype,np.integer) and np.all(f>=0) and np.all(f<nv),"Invalid indices")
        for i,(a,b) in enumerate(((0,1),(1,2),(2,0))):
            codes[i*n+start:i*n+start+len(f)]=edge_key(f[:,a],f[:,b])
    codes.sort(kind="quicksort")
    bad,counts,control=[],[],[]
    nbad=0
    histogram=np.zeros(10,np.int64)
    start=0
    while start<len(codes):
        end=min(start+batch,len(codes))
        if end<len(codes):
            end=int(np.searchsorted(codes,codes[end-1],side="right"))
        block=codes[start:end]
        starts=np.r_[0,np.flatnonzero(block[1:]!=block[:-1])+1]
        ends=np.r_[starts[1:],len(block)]
        sizes=ends-starts
        histogram+=np.bincount(np.minimum(sizes,9),minlength=10)
        select=sizes>2
        nbad+=int(select.sum())
        require(nbad<=DEFECT_LIMIT,"Defective edge evidence limit exceeded")
        if select.any():
            bad.append(block[starts[select]].copy())
            counts.append(sizes[select].astype(np.int32))
        good=np.flatnonzero(sizes==2)
        if len(good):
            idx=good[np.linspace(0,len(good)-1,min(16,len(good)),dtype=np.int64)]
            control.append(block[starts[idx]].copy())
        start=end
    def cat(xs,dtype):
        return np.concatenate(xs).astype(dtype,copy=False) if xs else np.empty(0,dtype)
    return dict(keys=cat(bad,np.uint64),incidence=cat(counts,np.int32),
        controls=cat(control,np.uint64),
        histogram={str(i) if i<9 else "9+":int(histogram[i]) for i in range(1,10)})


def quad_support(faces,keys,quad_indices,batch=BATCH):
    """Verify every emitted triangle pair against actual native quad and split tables.

    For each defective edge, count incident triangles and distinct native quads.
    A diagonal has two hits within one quad, unlike a quad side.
    """
    require(batch>0 and batch%2==0 and len(faces)==2*len(quad_indices),"Invalid native pairing")
    require(keys.dtype==np.uint64 and keys.ndim==1 and np.all(keys[1:]>keys[:-1]),"Invalid defect keys")
    counts=np.zeros(len(keys),np.int32)
    quads=np.zeros_like(counts)
    multi=np.zeros_like(counts)
    for start in range(0,len(faces),batch):
        f=host(faces[start:start+batch])
        q=host(quad_indices[start//2:(start+len(f))//2])
        paired=f.reshape(-1,6)
        valid=np.zeros(len(q),bool)
        for split in SPLITS:
            valid|=np.all(paired==q[:,split],axis=1)
        require(valid.all(),"Native triangles do not match emitted quad split tables")
        if not len(keys):
            continue
        k=np.stack([edge_key(f[:,a],f[:,b]) for a,b in ((0,1),(1,2),(2,0))],axis=1).reshape(-1)
        pos=np.searchsorted(keys,k)
        ok=pos<len(keys)
        ok[ok]=keys[pos[ok]]==k[ok]
        rows=np.flatnonzero(ok)
        if not len(rows):
            continue
        defect=pos[rows].astype(np.uint64)
        quad=((rows//3+start)//2).astype(np.uint64)
        packed=(defect<<np.uint64(32))|quad
        unique,frequency=np.unique(packed,return_counts=True)
        ids=(unique>>np.uint64(32)).astype(np.int64)
        np.add.at(counts,ids,frequency.astype(np.int32))
        np.add.at(quads,ids,1)
        np.add.at(multi,ids,(frequency>1).astype(np.int32))
    return counts,quads,multi


def shared_face_corners(cells):
    """Return normal axis and cyclic grid corners; axis -1 for nonadjacent pairs."""
    cells=np.asarray(cells)
    require(cells.ndim==3 and cells.shape[1:]==(2,3) and np.issubdtype(cells.dtype,np.integer),
            "Expected integer pairs of cell coordinates")
    diff=np.abs(cells[:,0].astype(np.int64)-cells[:,1])
    adjacent=diff.sum(axis=1)==1
    axes=np.full(len(cells),-1,np.int8)
    axes[adjacent]=np.argmax(diff[adjacent],axis=1).astype(np.int8)
    corners=np.zeros((len(cells),4,3),np.int32)
    for axis in range(3):
        mask=axes==axis
        if not mask.any():
            continue
        origin=np.maximum(cells[mask,0],cells[mask,1]).astype(np.int32)
        other=[a for a in range(3) if a!=axis]
        offset=np.zeros((4,3),np.int32)
        offset[:,other]=np.array([[0,0],[1,0],[1,1],[0,1]],np.int32)
        corners[mask]=origin[:,None,:]+offset
    return axes,corners


def alternating(values):
    """Strict alternating nonzero signs. Exact zero is a separate category."""
    a=np.asarray(values)
    require(a.ndim==2 and a.shape[1]==4,"Expected four cyclic scalar values")
    s=a<0
    return np.isfinite(a).all(axis=1)&(a!=0).all(axis=1)&(s[:,0]==s[:,2])&(s[:,1]==s[:,3])&(s[:,0]!=s[:,1])


def field_attribution(pairs,state,lookup,resolution,batch=65536):
    """Read actual native field values, not newly computed distances.

    Verify hash lookup indices against native grid coordinates before gathering.
    """
    import torch
    coords,unique=state["coords"],state["unique_verts"]
    grid,field=state["grid_verts"],state["distances_vert"]
    require(batch>0 and coords.ndim==2 and coords.shape[1]==3 and unique.ndim==1
            and grid.ndim==2 and grid.shape[1]==3 and field.numel()==len(grid),
            "Unexpected native state shapes")
    cells=np.empty((len(pairs),2,3),np.int32)
    values=np.full((len(pairs),4),np.nan,np.float32)
    axes=np.full(len(pairs),-1,np.int8)
    for start in range(0,len(pairs),batch):
        pair=pairs[start:start+batch]
        end=start+len(pair)
        idx=torch.as_tensor(pair,device=coords.device,dtype=torch.long)
        c=host(coords[unique[idx].long()])
        require(c.dtype==np.int32 and np.all(c>=0) and np.all(c<resolution),"Invalid native cell mapping")
        cells[start:end]=c
        ax,corner=shared_face_corners(c)
        axes[start:end]=ax
        adj=ax>=0
        if not adj.any():
            continue
        flat=np.ascontiguousarray(corner[adj].reshape(-1,3))
        q=torch.as_tensor(flat,device=coords.device,dtype=torch.int32)
        key=torch.cat([torch.zeros_like(q[:,:1]),q],dim=1)
        ids=lookup(*state["hashmap_vert"],key,resolution+1,resolution+1,resolution+1).long().reshape(-1)
        require(len(ids)==len(q) and bool((ids>=0).all()) and bool((ids<len(grid)).all()),
                "Native grid lookup missing expected shared face corner")
        require(torch.equal(grid[ids],q),"Native hash lookup coordinate mismatch")
        a=host(field.reshape(-1)[ids]).reshape(-1,4)
        require(a.dtype==np.float32 and np.isfinite(a).all(),"Invalid native scalar values")
        values[start:end][adj]=a
    return dict(pairs=pairs,cells=cells,axes=axes,values=values)


def attribution_summary(data,incidence=None,quad_counts=None):
    ax,v=data["axes"],data["values"]
    checker=alternating(v)
    adjacent=ax>=0
    zeros=adjacent&(v==0).any(axis=1)
    result=dict(edges=len(ax),face_adjacent=int(adjacent.sum()),not_face_adjacent=int((~adjacent).sum()),
        exact_zero_corners=int(zeros.sum()),strict_checkerboard=int(checker.sum()),
        checkerboard_fraction=float(checker.sum()/max(1,len(ax))),
        adjacent_noncheckerboard=int((adjacent&~checker).sum()))
    if incidence is not None:
        supported=(incidence==4)&(quad_counts==4)
        explained=checker&supported
        result.update(four_incident_faces=int((incidence==4).sum()),four_distinct_quads=int(supported.sum()),
            checkerboard_four_distinct_quads=int(explained.sum()),
            explained_fraction=float(explained.sum()/max(1,len(ax))))
    return result


def native_with_state(fn,*args,**kwargs):
    """Scope a return-event observer to the actual unmodified Python native DC function."""
    require(sys.gettrace() is None,"Existing Python trace prevents isolated observation")
    names=("coords","unique_verts","grid_verts","distances_vert","hashmap_vert","quad_indices")
    state={}
    def local(frame,event,arg):
        if event=="return" and arg is not None:
            state.update({name:frame.f_locals[name] for name in names})
        return local
    def trace(frame,event,arg):
        if event=="call" and frame.f_code is fn.__code__:
            frame.f_trace_lines=False
            return local
        return None
    sys.settrace(trace)
    try:
        result=fn(*args,**kwargs)
    finally:
        sys.settrace(None)
    require(set(state)==set(names),"Native remesh return state not observed")
    require(len(result)==2 and len(result[0])==len(state["unique_verts"]) and
            len(result[1])==2*len(state["quad_indices"]),"Native output mapping mismatch")
    return result,state
