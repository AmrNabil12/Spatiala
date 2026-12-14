"""Test 24: bounded host construction of the complete narrow-band selective mesh."""
import hashlib
import time
import numpy as np
if __package__:
    from .dc_census import (BATCH,MAX_CELLS,MAX_QUADS,BITS,CORNER_WEIGHTS,
        EDGE_LOOKUP,bitcount16,quad_records,inventory,require,host)
    from .dc_components import CORNERS,EDGE_CORNERS,cell_components,native_cell_values
    from .edge_audit import full_index_audit,FACE_LIMIT
else:
    from dc_census import (BATCH,MAX_CELLS,MAX_QUADS,BITS,CORNER_WEIGHTS,
        EDGE_LOOKUP,bitcount16,quad_records,inventory,require,host)
    from dc_components import CORNERS,EDGE_CORNERS,cell_components,native_cell_values
    from edge_audit import full_index_audit,FACE_LIMIT

RESOLUTION=1536
INSET=.01
AXES=np.repeat(np.arange(3,dtype=np.int32),4)
ROOTS=np.arange(12,dtype=np.int8)


def decode_xyz(key):
    k=np.asarray(key,dtype=np.uint64)
    return np.stack((k>>np.uint64(22),(k>>np.uint64(11))&np.uint64(2047),k&np.uint64(2047)),axis=-1).astype(np.int32)


def place(p,origin,free,band):
    rel=p-origin
    rel=np.where(free,np.clip(rel,INSET,1-INSET),0.)
    return (((origin+rel)/RESOLUTION-.5)*((RESOLUTION+3*band)/RESOLUTION)).astype(np.float32)


def canonical_ring(cells,values,q):
    """Match Test 12 ordering, independently of native cyclic start/winding."""
    c=cells[q]
    origin=c.max(axis=1)
    span=origin-c.min(axis=1)
    require(np.all((span==0)|(span==1)) and np.all(span.sum(axis=1)==2),"Invalid star span")
    axis=span.argmin(axis=1)
    off=origin[:,None,:]-c
    row=np.arange(len(q))
    u=off[row[:,None],np.arange(4)[None,:],((axis+1)%3)[:,None]]
    w=off[row[:,None],np.arange(4)[None,:],((axis+2)%3)[:,None]]
    slot=np.where(w==0,u,3-u)
    require(np.all(np.sort(slot,axis=1)==np.arange(4)),"Duplicate star slot")
    ring=np.take_along_axis(q,np.argsort(slot,axis=1),axis=1)
    ci=(origin-cells[ring[:,0]])@CORNER_WEIGHTS
    low=values[ring[:,0],ci].astype(np.float64)
    high=values[ring[:,0],ci+(1<<axis)].astype(np.float64)
    require(np.all((low<0)!=(high<0)) and np.all(low!=0) and np.all(high!=0),"Invalid strict crossing")
    reverse=low>0
    ring[reverse]=ring[reverse][:,[0,3,2,1]]
    point=origin.astype(np.float64)
    point[row,axis]+=low/(low-high)
    return ring,origin,axis,np.where(low<0,1.,-1.),point


def component_layout(labels,batch):
    n=len(labels)
    masks=np.empty(n,np.uint16)
    starts=np.empty(n+1,np.int32);starts[0]=0
    total=0
    for start in range(0,n,batch):
        stop=min(start+batch,n);l=labels[start:stop]
        roots=l==ROOTS
        masks[start:stop]=np.sum(roots.astype(np.uint16)*BITS,axis=1,dtype=np.uint16)
        counts=roots.sum(axis=1)
        require(np.all(counts>0),"Referenced native cell has no contour component")
        cs=np.cumsum(counts,dtype=np.int64)+total
        total=int(cs[-1]);require(total<2**31,"Component index overflow")
        starts[start+1:stop+1]=cs
    return masks,starts


def component_ids(cells,lab,masks,starts):
    require(np.all((lab>=0)&(lab<12)),"Invalid component root")
    bit=BITS[lab]
    m=masks[cells]
    require(np.all((m&bit)!=0),"Unknown component root")
    return (starts[cells]+bitcount16(m&(bit-np.uint16(1)))).astype(np.int32)


def write_components(out,cells,values,labels,masks,starts,band,batch):
    for start in range(0,len(cells),batch):
        stop=min(start+batch,len(cells))
        l=labels[start:stop];v=values[start:stop];c=cells[start:stop]
        ci,ei=np.nonzero(l>=0)
        axis=AXES[ei]
        origin=c[ci]+CORNERS[EDGE_CORNERS[ei,0]]
        lo=v[ci,EDGE_CORNERS[ei,0]].astype(np.float64);hi=v[ci,EDGE_CORNERS[ei,1]].astype(np.float64)
        require(np.all((lo<0)!=(hi<0)) and np.all(lo!=0) and np.all(hi!=0),"Invalid strict component samples")
        p=origin.astype(np.float64);p[np.arange(len(p)),axis]+=lo/(lo-hi)
        first,last=int(starts[start]),int(starts[stop]);count=last-first
        ids=component_ids(ci+start,l[ci,ei],masks,starts)-first
        counts=np.bincount(ids,minlength=count)
        require(np.all(counts>0),"Unused component root")
        centers=np.column_stack([np.bincount(ids,weights=p[:,a],minlength=count)/counts for a in range(3)])
        own=np.repeat(c,np.diff(starts[start:stop+1]),axis=0)
        out[first:last]=place(centers,own,np.ones_like(own,dtype=bool),band)


def arc_positions(keys,left_cells,cells,values,band):
    face=keys//np.uint64(4);normal=(face%np.uint64(3)).astype(np.int32);origin=decode_xyz(face//np.uint64(3))
    j=(keys%np.uint64(4)).astype(np.int32)
    result=np.empty((len(keys),3),np.float32)
    for ax in range(3):
        ii=np.flatnonzero(normal==ax)
        if not len(ii):continue
        off=np.zeros((4,3),np.int32)
        off[:,[a for a in range(3) if a!=ax]]=[[0,0],[1,0],[1,1],[0,1]]
        corners=origin[ii,None,:]+off
        dx=corners-cells[left_cells[ii],None,:]
        require(np.all((dx==0)|(dx==1)),"Arc outside incident cell")
        q=values[left_cells[ii,None],dx@CORNER_WEIGHTS].astype(np.float64)
        require(np.all(q!=0) and np.all((q<0)!=(np.roll(q,-1,axis=1)<0)),"Arc is not a strict checkerboard")
        det=q[:,0]*q[:,2]-q[:,1]*q[:,3]
        require(np.all(det!=0),"Singular arc")
        e=j[ii];other=np.where(det>0,e^1,3-e);row=np.arange(len(ii))
        require(np.all(e<other),"Arc identity is not canonical")
        pts=[]
        for k in (e,other):
            m=(k+1)%4
            a=corners[row,k].astype(np.float64);b=corners[row,m].astype(np.float64)
            pts.append(a+(b-a)*(q[row,k]/(q[row,k]-q[row,m]))[:,None])
        result[ii]=place((pts[0]+pts[1])*.5,origin[ii],np.arange(3)[None,:]!=ax,band)
    return result


def signed_area(v,f,axis,sign):
    a,b,c=v[f].astype(np.float64).transpose(1,0,2)
    return np.cross(b-a,c-a)[np.arange(len(f)),axis]*sign


def diagonal(v,ring,axis,sign):
    a=ring[:,[0,1,2,0,2,3]].reshape(-1,2,3)
    b=ring[:,[0,1,3,1,2,3]].reshape(-1,2,3)
    x=np.repeat(axis,2);s=np.repeat(sign,2)
    aa=signed_area(v,a.reshape(-1,3),x,s).reshape(-1,2).min(axis=1)
    bb=signed_area(v,b.reshape(-1,3),x,s).reshape(-1,2).min(axis=1)
    return np.where((bb>aa)[:,None,None],b,a).reshape(-1,3)


def assemble(cells,values,labels,quads,band=.5,batch=BATCH,headroom=None):
    """Two passes over emitted native stars, bounded scratch and exact output sizing."""
    require(quads.ndim==2 and quads.shape[1]==4 and quads.dtype==np.int32 and batch>0,
            "Invalid compact quad array")
    require(np.all(np.isfinite(values)),"Nonfinite field")
    get=lambda a,b:quads[a:b]
    t=time.monotonic()
    report,keys=inventory(cells,values,labels,len(quads),get,batch,headroom=headroom,return_ambiguous_keys=True)
    require(report["full_fan_combinatorial_preconditions"] and
            report["all_cell_crossings"]==report["emitted_cell_crossings"],"Incomplete or singular native field: "+str(report))
    census_s=time.monotonic()-t
    size=report["storage"]["selective_fan"]
    n=len(cells);nc=report["referenced_component_vertices"];nt=report["quads_touching_ambiguous_faces"];na=report["ambiguous_arcs"]
    nv,nf=size["vertices"],size["triangles"]
    require(nv==nc+nt+na and 0<nv<2**31 and 0<nf<=FACE_LIMIT and len(keys)==na,"Output size or arc limit")
    bound=12*(nv+nf)+6*n+na+512*1024**2
    if headroom is not None:require(headroom()>=bound,"Insufficient host RAM for selective arrays")
    t=time.monotonic()
    masks,starts=component_layout(labels,batch)
    require(int(starts[-1])==nc,"Full component count mismatch")
    v=np.empty((nv,3),np.float32);f=np.empty((nf,3),np.int32)
    write_components(v,cells,values,labels,masks,starts,band,batch)
    written=np.zeros(na,bool);fc=tc=bad=amb_sides=0;min_area=float("inf")
    bad_examples=[]
    for start in range(0,len(quads),batch):
        q,origin,axis,sign,point=canonical_ring(cells,values,quads[start:start+batch])
        _,ak,_,lab,amb=quad_records(cells,values,labels,q)
        ring=component_ids(q,lab,masks,starts)
        touched=amb.any(axis=1);ix=np.flatnonzero(touched);count=len(ix)
        cid=np.full(len(q),-1,np.int32)
        require(tc+count<=nt,"Too many touched stars")
        cid[ix]=nc+tc+np.arange(count,dtype=np.int32)
        v[nc+tc:nc+tc+count]=place(point[ix],origin[ix],np.arange(3)[None,:]==axis[ix,None],band)
        tc+=count
        split=amb.ravel();nside=int(split.sum());amb_sides+=nside
        mid=np.full(len(ak),-1,np.int32)
        if nside:
            aa=ak[split];ids=np.searchsorted(keys,aa)
            require(np.all(ids<na) and np.array_equal(keys[ids],aa),"Missing global ambiguous arc")
            pos=arc_positions(aa,q.ravel()[split],cells,values,band)
            unique,first,inv=np.unique(ids,return_index=True,return_inverse=True)
            require(np.array_equal(pos,pos[first][inv.reshape(-1)]),"Arc position disagrees within chunk")
            old=written[unique]
            require(np.array_equal(v[nc+nt+unique[old]],pos[first[old]]),"Arc position disagrees across chunks")
            v[nc+nt+unique]=pos[first];written[unique]=True
            mid[split]=nc+nt+ids
        mid=mid.reshape(-1,4)
        plain=np.flatnonzero(~touched)
        pieces=[diagonal(v,ring[plain],axis[plain],sign[plain])];owners=[np.repeat(plain,2)]
        for i in range(4):
            j=(i+1)%4;reg=np.flatnonzero(touched&~amb[:,i]);sp=np.flatnonzero(touched&amb[:,i])
            pieces.append(np.column_stack((cid[reg],ring[reg,i],ring[reg,j])));owners.append(reg)
            pieces.extend((np.column_stack((cid[sp],ring[sp,i],mid[sp,i])),np.column_stack((cid[sp],mid[sp,i],ring[sp,j]))));owners.extend((sp,sp))
        block=np.concatenate(pieces).astype(np.int32,copy=False);owner=np.concatenate(owners)
        require(len(block)==2*len(q)+2*count+nside and fc+len(block)<=nf,"Chunk face count mismatch")
        area=signed_area(v,block,axis[owner],sign[owner])*(RESOLUTION/((RESOLUTION+3*band)/RESOLUTION))**2
        fail=np.flatnonzero(area<=0);bad+=len(fail);min_area=min(min_area,float(area.min()))
        for k in fail[:max(0,16-len(bad_examples))]:
            bad_examples.append(dict(face=int(fc+k),primal_origin=origin[owner[k]].tolist(),axis=int(axis[owner[k]]),projected_double_area_voxel2=float(area[k]),triangle=v[block[k]].tolist()))
        f[fc:fc+len(block)]=block;fc+=len(block)
    require(fc==nf and tc==nt and amb_sides==report["ambiguous_side_occurrences"] and written.all(),"Global emission count mismatch")
    return v,f,dict(census=report,census_seconds=census_s,assembly_seconds=time.monotonic()-t,
        assembly_host_guard_bytes=bound,vertices=nv,faces=nf,nonpositive_projected_faces=bad,
        minimum_projected_double_area_voxel2=min_area,projection_failure_examples=bad_examples)


def capture_fields(state,lookup,headroom,batch=BATCH):
    """Copy exact compact field once, then caller releases all native GPU state."""
    coords,unique=state["coords"],state["unique_verts"]
    quads=state["quad_indices"];n=len(unique);q=len(quads)
    require(0<n<=MAX_CELLS and 0<q<=MAX_QUADS and quads.shape==(q,4),"Native field limits")
    bound=56*n+16*q+1024**3
    require(headroom()>=bound,"Insufficient host RAM for field capture")
    c=np.empty((n,3),np.int32);v=np.empty((n,8),np.float32);l=np.empty((n,12),np.int8);f=np.empty((q,4),np.int32)
    for start in range(0,n,batch):
        stop=min(start+batch,n)
        cc=host(coords[unique[start:stop].long()])
        vv=native_cell_values(cc,state,lookup,RESOLUTION)
        c[start:stop]=cc;v[start:stop]=vv;l[start:stop]=cell_components(vv)["labels"]
    for start in range(0,q,batch):
        stop=min(start+batch,q);block=host(quads[start:stop])
        require(np.all(block>=0) and np.all(block<n),"Native compact quad indices outside field")
        f[start:stop]=block
    return c,v,l,f


def array_sha(a,batch=262144):
    h=hashlib.sha256()
    for start in range(0,len(a),batch):h.update(memoryview(np.ascontiguousarray(a[start:start+batch])).cast("B"))
    return h.hexdigest()


def exact_coincidences(v,batch=262144):
    """Count duplicate float32 positions without constructing a welded mesh."""
    order=np.lexsort((v[:,2],v[:,1],v[:,0]))
    count=0;examples=[]
    for start in range(1,len(v),batch):
        stop=min(start+batch,len(v))
        a,b=order[start-1:stop-1],order[start:stop]
        hit=np.flatnonzero(np.all(v[a]==v[b],axis=1));count+=len(hit)
        for k in hit[:max(0,16-len(examples))]:examples.append(dict(ids=[int(a[k]),int(b[k])],position=v[a[k]].tolist()))
    return count,examples


def audit(v,f,info,headroom=None):
    bound=24*len(f)+12*len(v)+1024**3
    if headroom is not None:require(headroom()>=bound,"Insufficient host RAM for full index audit")
    t=time.monotonic();index=full_index_audit(v,f)
    if headroom is not None:require(headroom()>=32*len(v)+512*1024**2,"Insufficient host RAM for exact coordinate sort")
    coincident,examples=exact_coincidences(v)
    # Independent reference coverage audit. No full vertex-link graph built.
    used=np.zeros(len(v),bool)
    quality_min=float("inf");low_quality=0
    for start in range(0,len(f),262144):
        face=f[start:start+262144];used[face.ravel()]=True
        a,b,c=v[face].astype(np.float64).transpose(1,0,2)
        ab=b-a;bc=c-b;ca=a-c
        area=np.linalg.norm(np.cross(ab,-ca),axis=1)
        den=sum(np.einsum("ij,ij->i",d,d) for d in (ab,bc,ca))
        quality=np.divide(2*np.sqrt(3)*area,den,out=np.zeros_like(area),where=den>0)
        quality_min=min(quality_min,float(quality.min()));low_quality+=int((quality<.01).sum())
    unused=int((~used).sum())
    gate=all(index[k]==0 for k in ("boundary_edges","nonmanifold_edges","winding_conflicts","zero_area_faces","repeated_index_faces"))
    return dict(index=index,coincident_vertices=coincident,coincidence_examples=examples,
        welded_index_identical=coincident==0,unused_vertices=unused,minimum_mean_ratio_quality=quality_min,
        quality_below_0_01=low_quality,vertex_sha256=array_sha(v),face_sha256=array_sha(f),audit_seconds=time.monotonic()-t,
        closed_edge_and_projection_gate=bool(gate and coincident==0 and unused==0 and info["nonpositive_projected_faces"]==0),
        global_vertex_link_audit_performed=False,global_intersection_audit_performed=False)
