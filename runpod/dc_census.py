"""Full-field native quad/contour census, without constructing replacement geometry."""
import time
import numpy as np
if __package__:
    from .dc_ambiguity import require,host
    from .dc_components import CORNERS,EDGE_CORNERS,cell_components,native_cell_values
    from .dc_neighborhoods import xyz_key
else:
    from dc_ambiguity import require,host
    from dc_components import CORNERS,EDGE_CORNERS,cell_components,native_cell_values
    from dc_neighborhoods import xyz_key

BATCH=65536
MAX_CELLS=32_000_000
MAX_QUADS=32_000_000
BITS=(1<<np.arange(12,dtype=np.uint16))
CORNER_WEIGHTS=np.array([1,2,4],np.int32)
EDGE_LOOKUP=np.full((3,8),-1,np.int8)
for i,(lo,hi) in enumerate(EDGE_CORNERS):
    EDGE_LOOKUP[(int(lo)^int(hi)).bit_length()-1,lo]=i


def census_budget(n,q):
    """Conservative host working allocation bound, excluding existing resident objects.
    All arrays fixed-width; sorting is in-place; grouped scans are bounded.
    """
    require(0<n<=MAX_CELLS and 0<q<=MAX_QUADS,"Full census size limit")
    return 64*n+48*q+2*1024**3


def projected_storage(n,q,c,a,hybrid_q,ambiguous_arcs,ambiguous_sides):
    """Exact packed output sizes for the specified connectivity designs.
    Selective fan: split only ambiguous sides, fan every touched quad; otherwise
    triangulate the component quad. Geometry and topology of this alternative
    are NOT certified by this count.
    """
    full_v=c+q+a
    full_f=8*q
    hybrid_v=c+hybrid_q+ambiguous_arcs
    hybrid_f=2*q+2*hybrid_q+ambiguous_sides
    def layout(v,f):
        return dict(vertices=v,triangles=f,vertex_bytes=12*v,face_bytes=12*f,
                    packed_mesh_bytes=12*(v+f),int32_indices_possible=v<2**31,
                    oriented_edge_sort_bytes=24*f)
    return dict(native=layout(n,2*q),explicit_fan=layout(full_v,full_f),
                selective_fan=layout(hybrid_v,hybrid_f),
                selective_fan_unvalidated=True)


def quad_records(cells,values,labels,quad):
    """Derive exact primal edge and all four cyclic shared-face arc keys."""
    q=np.asarray(quad)
    require(q.ndim==2 and q.shape[1]==4 and np.issubdtype(q.dtype,np.integer)
            and np.all(q>=0) and np.all(q<len(cells)),"Invalid native quad indices")
    cc=cells[q]
    lower,upper=cc.min(axis=1),cc.max(axis=1)
    span=upper-lower
    require(np.all((span==0)|(span==1)) and np.all(span.sum(axis=1)==2),"Quad is not a unit primal star")
    ax=span.argmin(axis=1)
    # Along the primal edge all four cells have the same coordinate;
    # across it the four incident cells surround the maximum corner.
    origin=upper
    offset=origin[:,None,:]-cc
    corner=offset@CORNER_WEIGHTS
    edge=EDGE_LOOKUP[ax[:,None],corner]
    require(np.all(edge>=0),"Invalid local primal edge")
    nxt=np.roll(cc,-1,axis=1)
    delta=np.abs(cc-nxt)
    require(np.all(delta.sum(axis=2)==1),"Noncyclic native quad")
    # Four distinct cell corners, not a repeated backtracking loop.
    sortcorner=np.sort(corner,axis=1)
    require(np.all(sortcorner[:,1:]!=sortcorner[:,:-1]),"Repeated cell in native quad")
    cv=values[q]
    low=np.take_along_axis(cv,corner[:,:,None],axis=2)[:,:,0]
    high=np.take_along_axis(cv,(corner+(1<<ax[:,None]))[:,:,None],axis=2)[:,:,0]
    require(np.all(low==low[:,:1]) and np.all(high==high[:,:1])
            and np.all((low<0)!=(high<0)),"Native quad crossing samples disagree")
    lab=labels[q,edge]
    require(np.all((lab>=0)&(lab<12)),"Native crossing lacks component label")
    star=xyz_key(origin)*np.uint64(3)+ax.astype(np.uint64)
    left=q.reshape(-1)
    right=np.roll(q,-1,axis=1).reshape(-1)
    normals=delta.argmax(axis=2).reshape(-1)
    fo=np.maximum(cells[left],cells[right])
    eo=np.repeat(origin,4,axis=0)
    ea=np.repeat(ax,4)
    arc=np.empty(len(left),np.uint64)
    ambiguous=np.zeros(len(left),bool)
    for normal in range(3):
        ii=np.flatnonzero(normals==normal)
        if not len(ii):continue
        t=[d for d in range(3) if d!=normal]
        off=np.zeros((4,3),np.int32)
        off[:,t]=[[0,0],[1,0],[1,1],[0,1]]
        corners=fo[ii,None,:]+off
        def read(ids):
            dx=corners-cells[ids[ii],None,:]
            require(np.all((dx==0)|(dx==1)),"Shared face outside cell")
            return values[ids[ii,None],dx@CORNER_WEIGHTS]
        a=read(left)
        require(np.array_equal(a,read(right)),"Shared native face mismatch")
        b=np.roll(a,-1,axis=1)
        crosses=(a<0)!=(b<0)
        num=crosses.sum(axis=1)
        cn=np.roll(corners,-1,axis=1)
        axes=np.abs(cn-corners).argmax(axis=2)
        org=np.minimum(cn,corners)
        current=(axes==ea[ii,None])&np.all(org==eo[ii,None,:],axis=2)
        require(np.all(current.sum(axis=1)==1) and np.all(np.isin(num,(2,4))),"Bad shared face crossing")
        row=np.arange(len(ii))
        j=current.argmax(axis=1)
        require(np.all(crosses[row,j]),"Native edge not a face crossing")
        det=a[:,0].astype(np.float64)*a[:,2]-a[:,1].astype(np.float64)*a[:,3]
        paired=np.where(det>=0,j^1,3-j)
        regular=num==2
        other=crosses.copy();other[row,j]=False
        paired[regular]=other[regular].argmax(axis=1)
        require(np.all(paired!=j) and np.all(crosses[row,paired]),"Invalid shared arc pairing")
        arc[ii]=(xyz_key(fo[ii])*np.uint64(3)+np.uint64(normal))*np.uint64(4)+np.minimum(j,paired).astype(np.uint64)
        ambiguous[ii]=num==4
    return star,arc,edge,lab,ambiguous.reshape(-1,4)


def group_histogram_inplace(keys,batch=262144,already_sorted=False):
    """Bounded scan of globally sorted keys, preserving groups across chunk boundaries."""
    require(keys.ndim==1 and keys.dtype==np.uint64 and batch>0,"Invalid key array")
    if not already_sorted:keys.sort()
    hist={}
    last=None
    carry=0
    for start in range(0,len(keys),batch):
        block=keys[start:start+batch]
        if not len(block):continue
        cuts=np.r_[0,np.flatnonzero(block[1:]!=block[:-1])+1,len(block)]
        sizes=np.diff(cuts)
        if last is not None:
            if int(block[0])==last:sizes[0]+=carry
            else:hist[str(carry)]=hist.get(str(carry),0)+1
        tail=int(sizes[-1])
        unique,counts=np.unique(sizes[:-1],return_counts=True)
        for k,v in zip(unique,counts):
            hist[str(int(k))]=hist.get(str(int(k)),0)+int(v)
        last=int(block[-1]);carry=tail
    if last is not None:hist[str(carry)]=hist.get(str(carry),0)+1
    require(sum(int(k)*v for k,v in hist.items())==len(keys),"Key grouping lost records")
    return hist


def bitcount16(a):
    table=np.array([i.bit_count() for i in range(256)],np.uint8)
    return table[a&255]+table[a>>8]


def inventory(cells,values,labels,quad_count,get_quads,batch=BATCH,headroom=None,return_ambiguous_keys=False):
    """Census all native emitted quads, not all potential stars of the sparse grid."""
    n=len(cells);q=int(quad_count)
    require(cells.shape==(n,3) and cells.dtype==np.int32 and values.shape==(n,8)
            and values.dtype==np.float32 and labels.shape==(n,12) and labels.dtype==np.int8
            and 0<n<=MAX_CELLS and 0<q<=MAX_QUADS and batch>0,"Invalid census arrays")
    if headroom is not None:
        require(headroom()>=40*q+8*n+512*1024**2,"Insufficient host RAM for census record arrays")
    stars=np.empty(q,np.uint64)
    arcs=np.empty(q*4,np.uint64)
    used_edges=np.zeros(n,np.uint16)
    used_components=np.zeros(n,np.uint16)
    amb_sides=touched=0
    # Retain exact ambiguous arc identities separately using high-bit tag on arc
    # keys; it is impossible for a regular face to share the same face identity.
    flag=np.uint64(1)<<np.uint64(63)
    for start in range(0,q,batch):
        stop=min(start+batch,q)
        quad=get_quads(start,stop)
        require(len(quad)==stop-start,"Native quad chunk size mismatch")
        sk,ak,edge,lab,amb=quad_records(cells,values,labels,quad)
        stars[start:stop]=sk
        arcs[4*start:4*stop]=ak|(amb.ravel().astype(np.uint64)*flag)
        np.bitwise_or.at(used_edges,quad.ravel(),BITS[edge.ravel()])
        np.bitwise_or.at(used_components,quad.ravel(),BITS[lab.ravel()])
        amb_sides+=int(amb.sum())
        touched+=int(amb.any(axis=1).sum())
    star_hist=group_histogram_inplace(stars)
    del stars
    # Sort once; high bit separates ambiguous and regular groups.
    arcs.sort()
    split=int(np.searchsorted(arcs,flag))
    regular_hist=group_histogram_inplace(arcs[:split],already_sorted=True)
    ambiguous_hist=group_histogram_inplace(arcs[split:],already_sorted=True)
    require(sum(int(k)*v for k,v in ambiguous_hist.items())==amb_sides,"Ambiguous side count mismatch")
    # One physical face cannot be both regular and ambiguous because its four
    # native values are checked on both cells in every record.
    ambiguous_keys=None
    if return_ambiguous_keys:
        require(ambiguous_hist in ({}, {'2':sum(ambiguous_hist.values())}), 'Ambiguous arc incidences must be paired')
        ambiguous_keys=(arcs[split::2]&~flag).copy()
    del arcs
    cross_count=used_count=components=missing_used_component_edges=unreferenced=zero_cells=singular_cells=0
    component_hist={}
    for start in range(0,n,batch):
        stop=min(start+batch,n);l=labels[start:stop];v=values[start:stop]
        cross=(v[:,EDGE_CORNERS[:,0]]<0)!=(v[:,EDGE_CORNERS[:,1]]<0)
        require(np.array_equal(cross,l>=0),"Cell crossing labels inconsistent")
        present=(used_edges[start:stop,None]&BITS)!=0
        require(np.all(~present|cross),"Used edge absent from cell crossing graph")
        active=used_components[start:stop]
        referenced=(active[:,None]&BITS[np.maximum(l,0)])!=0
        cross_count+=int(cross.sum());used_count+=int(present.sum())
        components+=int(bitcount16(active).sum())
        unreferenced+=int(np.sum(active==0))
        missing_used_component_edges+=int(np.sum(cross&referenced&~present))
        g=cell_components(v,batch=batch)
        require(np.array_equal(g["labels"],l),"Cell graph replay mismatch")
        zero_cells+=int(g["zero_corner"].sum());singular_cells+=int(np.sum(g["singular_faces"]>0))
        for k in range(5):component_hist[str(k)]=component_hist.get(str(k),0)+int(np.sum(g["components"]==k))
    regular=sum(regular_hist.values());ambiguous=sum(ambiguous_hist.values())
    require(used_count==4*q or star_hist!={"1":q},"Unique stars disagree with used crossing slots")
    storage=projected_storage(n,q,components,regular+ambiguous,touched,ambiguous,amb_sides)
    paired=all(k=="2" for k in (*regular_hist,*ambiguous_hist))
    result=dict(native_vertices=n,native_quads=q,unique_star_histogram=star_hist,
        regular_arc_incidence=regular_hist,ambiguous_arc_incidence=ambiguous_hist,
        regular_arcs=regular,ambiguous_arcs=ambiguous,ambiguous_side_occurrences=amb_sides,
        quads_touching_ambiguous_faces=touched,all_cell_crossings=cross_count,emitted_cell_crossings=used_count,
        missing_crossings_in_referenced_components=missing_used_component_edges,
        referenced_component_vertices=components,unreferenced_native_vertices=unreferenced,
        zero_corner_cells=zero_cells,singular_face_cells=singular_cells,cell_component_histogram=component_hist,
        full_fan_combinatorial_preconditions=bool(star_hist=={"1":q} and paired
            and missing_used_component_edges==0 and unreferenced==0 and zero_cells==0 and singular_cells==0),
        storage=storage)
    return (result,ambiguous_keys) if return_ambiguous_keys else result


def native_inventory(state,lookup,resolution=1536,batch=BATCH):
    """Read one bounded native output-cell chunk at a time; no full GPU copy."""
    import torch
    if __package__:
        from .cavity_test9 import host_headroom
    else:
        from cavity_test9 import host_headroom
    coords,unique=state["coords"],state["unique_verts"]
    quads=state["quad_indices"]
    n=len(unique);q=len(quads)
    require(quads.ndim==2 and quads.shape[1]==4,"Unexpected native quad shape")
    budget=census_budget(n,q)
    require(host_headroom()>=budget,"Insufficient host RAM for bounded full-field census")
    t=time.monotonic()
    cells=np.empty((n,3),np.int32);values=np.empty((n,8),np.float32);labels=np.empty((n,12),np.int8)
    for start in range(0,n,batch):
        stop=min(start+batch,n)
        c=host(coords[unique[start:stop].long()])
        v=native_cell_values(c,state,lookup,resolution)
        g=cell_components(v)
        cells[start:stop]=c;values[start:stop]=v;labels[start:stop]=g["labels"]
    field_s=time.monotonic()-t
    def get_quads(start,stop):
        return host(quads[start:stop]).astype(np.int32,copy=False)
    t=time.monotonic()
    result=inventory(cells,values,labels,q,get_quads,batch,headroom=host_headroom)
    result.update(active_native_cells=len(coords),native_grid_vertices=len(state["grid_verts"]),
                  host_allocation_guard_bytes=budget,field_capture_seconds=field_s,
                  census_seconds=time.monotonic()-t)
    return result
