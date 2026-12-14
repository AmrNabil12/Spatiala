"""Complete selected primal-edge stars using exact native sparse-grid samples."""
import sys
import numpy as np

if __package__:
    from .dc_ambiguity import require, host, alternating
    from .dc_components import (CORNERS,EDGE_CORNERS,native_cell_values,cell_components,classify_arcs)
else:
    from dc_ambiguity import require, host, alternating
    from dc_components import (CORNERS,EDGE_CORNERS,native_cell_values,cell_components,classify_arcs)

SAMPLE_PER_CLASS=16384
TARGET_LIMIT=150000
CLOSURE_LIMIT=1000000
ROUNDING_RISK_WORLD=2e-7
RESOLUTION=1536


def xyz_key(c):
    c=np.asarray(c)
    require(c.shape[-1]==3 and np.issubdtype(c.dtype,np.integer) and np.all(c>=0) and np.all(c<2048),"Invalid grid coordinates")
    a=c.astype(np.uint64)
    return (a[...,0]<<np.uint64(22))|(a[...,1]<<np.uint64(11))|a[...,2]


def face_corners(data):
    c=np.asarray(data["cells"])
    ax=np.asarray(data["axes"])
    require(c.shape==(len(ax),2,3) and np.all((ax>=0)&(ax<3)),"Expected adjacent defect cells")
    delta=np.abs(c[:,0]-c[:,1])
    require(np.all(delta.sum(axis=1)==1) and np.array_equal(delta.argmax(axis=1),ax),"Incorrect shared face axis")
    o=c.max(axis=1)
    q=np.broadcast_to(o[:,None,:],(len(o),4,3)).copy()
    for a in range(3):
        t=[x for x in range(3) if x!=a]
        offset=np.zeros((4,3),np.int32)
        offset[:,t]=[[0,0],[1,0],[1,1],[0,1]]
        q[ax==a]+=offset
    return q


def risk_faces(data,cells,rows,values,graph,result,band,batch=8192):
    """Include actual/near float32 endpoint coincidences in the mean-crossing prototype."""
    out=np.zeros(len(rows),bool)
    scale=(RESOLUTION+3*band)/RESOLUTION
    def world(v):
        return ((v/RESOLUTION-.5)*scale).astype(np.float32)
    ec=EDGE_CORNERS
    lo,hi=ec[:,0],ec[:,1]
    for start in range(0,len(rows),batch):
        stop=min(start+batch,len(rows))
        sl=slice(start,stop)
        d={"cells":data["cells"][sl],"axes":data["axes"][sl]}
        q=face_corners(d)
        f=data["values"][sl].astype(np.float64)
        fn=np.roll(f,-1,axis=1)
        p=q+(np.roll(q,-1,axis=1)-q)*(f/(f-fn))[:,:,None]
        det=result["determinant"][sl]
        idx=np.arange(len(f))
        mid=np.stack(((p[:,0]+p[idx,np.where(det>=0,1,3)])*.5,
                      (p[:,2]+p[idx,np.where(det>=0,3,1)])*.5),axis=1)
        r=rows[sl]
        cv=values[r].astype(np.float64)
        labels=graph["labels"][r]
        a,b=cv[:,:,lo],cv[:,:,hi]
        frac=np.divide(a,a-b,out=np.zeros_like(a),where=a!=b)
        pos=cells[r][:,:,None,:].astype(np.float64)+CORNERS[lo]+frac[:,:,:,None]*(CORNERS[hi]-CORNERS[lo])
        arc=result["arc_component_labels"][sl]
        mask=(labels[:,:,:,None]==arc[:,:,None,:])&(labels[:,:,:,None]>=0)
        count=mask.sum(axis=2)
        means=np.einsum("bsek,bsed->bskd",mask,pos)/np.maximum(count,1)[:,:,:,None]
        near=np.max(np.abs(world(means)-world(mid)[:,None,:,:]),axis=-1)<=ROUNDING_RISK_WORLD
        out[sl]=np.any(near&(count>0),axis=(1,2))
    return out


def select_targets(data,graph,rows,result,risk,band,sample=SAMPLE_PER_CLASS):
    """Coordinate-ordered deterministic cohorts, never sample away parallel/singular/risk cases."""
    c=result["classification"]
    require(len(c)==len(risk)==len(rows) and sample>0,"Invalid selection arrays")
    keys=xyz_key(data["cells"].max(axis=1))*np.uint64(3)+data["axes"].astype(np.uint64)
    require(len(np.unique(keys))==len(keys),"Duplicate shared face")
    reason=np.zeros(len(c),np.uint8)
    reason[c==0]|=1
    reason[(c<0)|(graph["singular_faces"][rows]>0).any(axis=1)|(result["determinant"]==0)]|=2
    reason[risk]|=4
    if band==1.:
        reason|=8
    else:
        for cls in (1,2):
            ix=np.flatnonzero(c==cls)
            ix=ix[np.argsort(keys[ix])]
            if len(ix):
                picked=ix[np.linspace(0,len(ix)-1,min(sample,len(ix)),dtype=np.int64)]
                reason[picked]|=8
    ix=np.flatnonzero(reason)
    ix=ix[np.argsort(keys[ix])]
    require(0<len(ix)<=TARGET_LIMIT,"Selected face budget exceeded")
    return ix,reason[ix]


def complete_neighborhood(data,resolution=RESOLUTION):
    """All four primal-edge stars incident to every selected checkerboard face."""
    q=face_corners(data)
    nxt=np.roll(q,-1,axis=1)
    axis=np.abs(q-nxt).argmax(axis=2).reshape(-1).astype(np.int32)
    origins=np.minimum(q,nxt).reshape(-1,3)
    keys=xyz_key(origins)*np.uint64(3)+axis.astype(np.uint64)
    _,first=np.unique(keys,return_index=True)
    origins,axis=origins[first],axis[first]
    blocks=[]
    for a in range(3):
        p=origins[axis==a]
        tang=[d for d in range(3) if d!=a]
        for u,w in ((-1,-1),(-1,0),(0,-1),(0,0)):
            off=np.zeros(3,np.int32)
            off[tang]=[u,w]
            blocks.append(p+off)
    cells=np.unique(np.concatenate(blocks,axis=0),axis=0).astype(np.int32,copy=False)
    require(0<len(cells)<=CLOSURE_LIMIT and np.all(cells>=0) and np.all(cells<resolution),
            "Closure exceeds cell budget or grid bounds")
    return cells,origins.astype(np.int32,copy=False),axis


def verify_stars(cells,values,origins,axes):
    """Independently verify all four stencils agree on both crossing samples."""
    key=xyz_key(cells)
    require(np.all(key[1:]>key[:-1]) and values.shape==(len(cells),8),"Invalid ordered cell stencils")
    count=0
    for a in range(3):
        p=origins[axes==a]
        tang=[d for d in range(3) if d!=a]
        baseline=None
        for u,w in ((-1,-1),(-1,0),(0,-1),(0,0)):
            off=np.zeros(3,np.int32)
            off[tang]=[u,w]
            k=xyz_key(p+off)
            i=np.searchsorted(key,k)
            require(np.all(i<len(key)) and np.array_equal(key[i],k),"Missing required star cell")
            low=int((-off)@np.array([1,2,4],np.int32))
            f=values[i][:,[low,low+(1<<a)]]
            require(np.all((f[:,0]<0)!=(f[:,1]<0)),"Required primal edge no longer crosses")
            if baseline is None:
                baseline=f
            else:
                require(np.array_equal(f,baseline),"Inconsistent shared-edge native scalars")
        count+=len(p)
    return count


def native_with_cells(fn,*args,**kwargs):
    """Observe return of unmodified pinned native DC; retain sparse voxel hash too."""
    require(sys.gettrace() is None,"Existing Python trace prevents isolated observation")
    names=("coords","unique_verts","grid_verts","distances_vert","hashmap_vert","quad_indices","hashmap_vox")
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


def verify_active_cells(cells,state,lookup,resolution=RESOLUTION,batch=32768):
    """Every requested closure cell must be an actual native active voxel."""
    import torch
    coords=state["coords"]
    for start in range(0,len(cells),batch):
        q=torch.as_tensor(cells[start:start+batch],device=coords.device,dtype=torch.int32)
        key=torch.cat([torch.zeros_like(q[:,:1]),q],dim=1)
        ids=lookup(*state["hashmap_vox"],key,resolution,resolution,resolution).long().reshape(-1)
        require(len(ids)==len(q) and bool((ids>=0).all()) and bool((ids<len(coords)).all()),"Closure cell absent from native active grid")
        require(torch.equal(coords[ids],q),"Native voxel hash returned wrong cell")


def gather_closure(data,state,lookup,band,cells,rows,values,graph,result):
    require(np.all(alternating(data["values"])) and np.all(data["axes"]>=0),"Unexpected non-checkerboard native defect")
    risk=risk_faces(data,cells,rows,values,graph,result,band)
    chosen,reason=select_targets(data,graph,rows,result,risk,band)
    target={k:a[chosen] for k,a in data.items()}
    closure,origins,axes=complete_neighborhood(target)
    verify_active_cells(closure,state,lookup)
    fields=native_cell_values(closure,state,lookup,RESOLUTION)
    stars=verify_stars(closure,fields,origins,axes)
    g=cell_components(fields)
    k=xyz_key(closure)
    rr=np.searchsorted(k,xyz_key(target["cells"]))
    require(np.all(rr<len(k)) and np.array_equal(closure[rr],target["cells"]),"Target cell mapping lost")
    require(np.array_equal(fields[rr],values[rows[chosen]]),"Closure changed original native stencils")
    r=classify_arcs(target,closure,rr.astype(np.int32),fields,g)
    require(np.array_equal(r["classification"],result["classification"][chosen]),"Closure changed target classification")
    require(np.array_equal(r["arc_component_labels"],result["arc_component_labels"][chosen]),"Closure changed target arc labels")
    report=dict(total_defects=len(rows),selected_faces=len(chosen),
        selected_parallel=int(np.sum(r["classification"]==0)),
        total_parallel=int(np.sum(result["classification"]==0)),
        total_rounding_risk=int(risk.sum()),selected_rounding_risk=int(np.sum((reason&4)!=0)),
        selected_singular_or_unresolved=int(np.sum((reason&2)!=0)),
        selected_classes={str(i):int(np.sum(r["classification"]==i)) for i in (-1,0,1,2)},
        closure_cells=len(closure),verified_complete_target_stars=stars,
        closure_zero_corner_cells=int(g["zero_corner"].sum()),
        closure_singular_cells=int(np.sum(g["singular_faces"]>0)))
    require(report["selected_parallel"]==report["total_parallel"] and
            report["selected_rounding_risk"]==report["total_rounding_risk"],"Mandatory target omitted")
    s=dict(cells=closure,values=fields,cell_rows=rr.astype(np.int32),
           **g,**r,selection_reason=reason,source_defect_rows=chosen.astype(np.int32),
           target_star_origins=origins,target_star_axes=axes)
    return report,target,s
