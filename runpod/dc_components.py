"""Component-aware contour graph on exact native cell corner samples.

Read-only feasibility experiment. The graph follows bilinear face contours,
not a complete trilinear interior topology oracle. No mesh is modified.
"""
import numpy as np

if __package__:
    from .dc_ambiguity import require, host, alternating
else:
    from dc_ambiguity import require, host, alternating

CORNERS=np.array([[(i>>a)&1 for a in range(3)] for i in range(8)],np.int32)
EDGE_CORNERS=np.array([(i,i|(1<<a)) for a in range(3) for i in range(8)
                       if not i&(1<<a)],np.int8)
_EDGE_IDS={tuple(sorted(map(int,e))):i for i,e in enumerate(EDGE_CORNERS)}
_faces=[]
for axis in range(3):
    tangents=[i for i in range(3) if i!=axis]
    for side in range(2):
        _faces.append([side*(1<<axis)+u*(1<<tangents[0])+v*(1<<tangents[1])
                       for u,v in ((0,0),(1,0),(1,1),(0,1))])
FACE_CORNERS=np.array(_faces,np.int8)
FACE_EDGES=np.array([[_EDGE_IDS[tuple(sorted((int(q[i]),int(q[(i+1)%4]))))]
                      for i in range(4)] for q in FACE_CORNERS],np.int8)
CELL_LIMIT=3_000_000


def determinant(values):
    """Float64 products of float32 samples; no epsilon sign perturbation."""
    q=np.asarray(values,dtype=np.float64)
    require(q.ndim==2 and q.shape[1]==4,"Expected cyclic face samples")
    return q[:,0]*q[:,2]-q[:,1]*q[:,3]


def cell_components(values,batch=65536,tie_positive=True):
    """Label each crossing cube edge by its face-contour cycle.

    Face order uses common global tangent axes on both sides. For alternating
    signs D>0 connects crossings (0,1),(2,3); D<0 connects (0,3),(1,2).
    D==0 is singular and counted separately; choose a consistent pairing for
    the experiment. Zero sample cells are flagged for separate interpretation.
    Each crossing edge must have degree exactly two in the local contour graph.
    """
    values=np.asarray(values)
    require(values.ndim==2 and values.shape[1]==8 and np.isfinite(values).all()
            and len(values)<=CELL_LIMIT and batch>0,"Invalid cell field")
    n=len(values)
    out=np.full((n,12),-1,np.int8)
    counts=np.zeros(n,np.int8)
    ambiguous=np.zeros(n,np.int8)
    ties=np.zeros(n,np.int8)
    zeros=(values==0).any(axis=1)
    roots=np.arange(12,dtype=np.int8)
    for start in range(0,n,batch):
        q=values[start:start+batch]
        s=q<0
        cross=s[:,EDGE_CORNERS[:,0]]!=s[:,EDGE_CORNERS[:,1]]
        lab=np.broadcast_to(roots,(len(q),12)).copy()
        degree=np.zeros_like(lab)
        def connect(e,f,mask):
            ids=np.flatnonzero(mask)
            if not len(ids):
                return
            degree[ids,e]+=1
            degree[ids,f]+=1
            a,b=lab[ids,e],lab[ids,f]
            lo,hi=np.minimum(a,b),np.maximum(a,b)
            block=lab[ids]
            lab[ids]=np.where(block==hi[:,None],lo[:,None],block)
        for corners,edges in zip(FACE_CORNERS,FACE_EDGES,strict=True):
            c=cross[:,edges]
            num=c.sum(axis=1)
            require(np.isin(num,(0,2,4)).all(),"Odd face crossings")
            regular=num==2
            for i in range(4):
                for j in range(i+1,4):
                    connect(edges[i],edges[j],regular&c[:,i]&c[:,j])
            amb=num==4
            det=determinant(q[:,corners])
            tie=amb&(det==0)
            positive=amb&((det>0)|(tie&tie_positive))
            negative=amb&~positive
            connect(edges[0],edges[1],positive)
            connect(edges[2],edges[3],positive)
            connect(edges[0],edges[3],negative)
            connect(edges[1],edges[2],negative)
            ambiguous[start:start+len(q)]+=amb.astype(np.int8)
            ties[start:start+len(q)]+=tie.astype(np.int8)
        require(np.array_equal(degree,2*cross.astype(np.int8)),"Invalid contour cycle degree")
        counts[start:start+len(q)]=np.sum(cross&(lab==roots),axis=1)
        lab[~cross]=-1
        out[start:start+len(q)]=lab
    return dict(labels=out,components=counts,ambiguous_faces=ambiguous,
                singular_faces=ties,zero_corner=zeros)


def native_cell_values(cells,state,lookup,resolution,batch=32768):
    """Read all eight native values using the same verified hash/coordinate mapping."""
    import torch
    cells=np.asarray(cells)
    require(cells.dtype==np.int32 and cells.ndim==2 and cells.shape[1]==3
            and len(cells)<=CELL_LIMIT and np.all(cells>=0) and np.all(cells<resolution)
            and batch>0,"Invalid native cells")
    grid,field=state["grid_verts"],state["distances_vert"]
    require(grid.ndim==2 and grid.shape[1]==3 and field.numel()==len(grid),"Invalid native field")
    result=np.empty((len(cells),8),np.float32)
    for start in range(0,len(cells),batch):
        c=cells[start:start+batch]
        q=torch.as_tensor(np.ascontiguousarray((c[:,None,:]+CORNERS).reshape(-1,3)),
                          device=grid.device,dtype=torch.int32)
        key=torch.cat([torch.zeros_like(q[:,:1]),q],dim=1)
        ids=lookup(*state["hashmap_vert"],key,resolution+1,resolution+1,resolution+1).long().reshape(-1)
        require(len(ids)==len(q) and bool((ids>=0).all()) and bool((ids<len(grid)).all()),
                "Native corner missing")
        require(torch.equal(grid[ids],q),"Native corner index mismatch")
        v=host(field.reshape(-1)[ids]).reshape(-1,8)
        require(v.dtype==np.float32 and np.isfinite(v).all(),"Invalid scalar")
        result[start:start+len(c)]=v
    return result


def unique_cells(data):
    c=np.asarray(data["cells"])
    require(c.dtype==np.int32 and c.ndim==3 and c.shape[1:]==(2,3),"Invalid defect cells")
    cells,inv=np.unique(c.reshape(-1,3),axis=0,return_inverse=True)
    require(len(cells)<=CELL_LIMIT,"Cell limit")
    return cells,inv.reshape(-1,2).astype(np.int32)


def classify_arcs(data,cells,rows,values,graph,tie_positive=True):
    """Classify whether the two shared-face arcs have distinct dual endpoints.

    0: both cells assign both arcs to the same component (parallel-edge alias).
    1: one cell separates arcs; 2: both cells separate arcs.
    -1: non-strict face or a zero-corner cell; singular determinant ties are
    separately flagged. This predicts local indexed separation only.
    """
    n=len(rows)
    require(rows.shape==(n,2) and len(data["axes"])==n and np.all(rows>=0)
            and np.all(rows<len(cells)) and np.array_equal(cells[rows],data["cells"]),
            "Defect cell mapping mismatch")
    classification=np.full(n,-1,np.int8)
    labels=np.full((n,2,2),-1,np.int8)
    face_values=np.asarray(data["values"])
    det=determinant(face_values)
    strict=alternating(face_values)&(data["axes"]>=0)
    for start in range(0,n,65536):
        stop=min(start+65536,n)
        ix=np.arange(start,stop,dtype=np.int64)
        ix=ix[strict[ix]]
        if not len(ix):
            continue
        r=rows[ix]
        axis=data["axes"][ix].astype(np.int64)
        c=data["cells"][ix]
        # The lower cell sees the shared face on its high side.
        side0=(c[np.arange(len(ix)),0,axis]<c[np.arange(len(ix)),1,axis]).astype(np.int64)
        faces=np.stack((2*axis+side0,2*axis+1-side0),axis=1)
        allv=values[r[:,:,None],FACE_CORNERS[faces]]
        require(np.array_equal(allv[:,0],face_values[ix]) and
                np.array_equal(allv[:,1],face_values[ix]),"Shared face samples disagree")
        labs=graph["labels"][r[:,:,None],FACE_EDGES[faces]]
        positive=(det[ix]>0)|((det[ix]==0)&tie_positive)
        e1=np.where(positive,1,3)
        e3=np.where(positive,3,1)
        l1=labs[np.arange(len(ix))[:,None],np.arange(2)[None,:],e1[:,None]]
        l3=labs[np.arange(len(ix))[:,None],np.arange(2)[None,:],e3[:,None]]
        require(np.array_equal(labs[:,:,0],l1) and np.array_equal(labs[:,:,2],l3)
                and np.all(labs>=0),"Component graph lost shared arc")
        labels[ix,:,0]=labs[:,:,0]
        labels[ix,:,1]=labs[:,:,2]
        split=(labs[:,:,0]!=labs[:,:,2]).sum(axis=1).astype(np.int8)
        valid=~graph["zero_corner"][r].any(axis=1)
        classification[ix[valid]]=split[valid]
    return dict(classification=classification,arc_component_labels=labels,determinant=det)


def summarize(data,rows,graph,result):
    c=result["classification"]
    # All class 0 cases retain parallel edges even with one vertex per cycle.
    # An explicit vertex per shared face arc would distinguish these endpoint
    # pairs, but full global connectivity and geometric quality are untested.
    return dict(defects=len(c),unique_cells=len(graph["components"]),
        component_histogram={str(i):int(np.sum(graph["components"]==i)) for i in range(5)},
        max_components=int(graph["components"].max()) if len(graph["components"]) else 0,
        cells_with_multiple_components=int(np.sum(graph["components"]>1)),
        cells_with_zero_corners=int(graph["zero_corner"].sum()),
        cells_with_singular_faces=int(np.sum(graph["singular_faces"]>0)),
        shared_singular_determinants=int(np.sum(result["determinant"]==0)),
        unresolved=int(np.sum(c<0)),neither_side_separates=int(np.sum(c==0)),
        one_side_separates=int(np.sum(c==1)),both_sides_separate=int(np.sum(c==2)),
        component_only_local_separation_fraction=float(np.sum(c>0)/max(1,len(c))),
        parallel_edge_cases=int(np.sum(c==0)))
