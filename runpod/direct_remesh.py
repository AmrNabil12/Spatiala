"""Bounded-workspace equivalent of CuMesh narrow-band UDF remeshing.

Retain a single full reference BVH and original face IDs. Query chunks
and connectivity assembly do not approximate, prune, or lower resolution.
Native sparse-grid and BVH allocations still require hardware qualification.
"""
import logging
import os
import torch

if __package__:
    from .device_memory import require_workspace, mark_profile_stage, check_active_budget
else:
    from device_memory import require_workspace, mark_profile_stage, check_active_budget

LOG=logging.getLogger(__name__)


def chunk_rows():
    n=int(os.getenv("SPATIALA_REMESH_CHUNK_ROWS","262144"))
    if n<1024 or n>2097152:
        raise ValueError("SPATIALA_REMESH_CHUNK_ROWS must be 1024..2097152")
    return n


def direct_enabled():
    return (os.getenv("SPATIALA_GEOMETRY_PRESERVE")=="1"
            and os.getenv("SPATIALA_GEOMETRY_INITIAL_MODE","direct")=="direct")


def check_device(tensor, estimated_bytes, stage):
    if tensor.is_cuda:
        require_workspace(estimated_bytes,stage)


def build_reference(vertices,faces):
    """Use native full-resolution BVH, but no redundant source CuMesh instance.

    Conservative planning estimate, not an allocation guarantee. The native
    builder owns memory outside the torch allocator.
    """
    import cumesh
    if __package__:
        from .geometry_audit import host_guard,record
    else:
        from geometry_audit import host_guard,record
    if len(faces)<=8:
        raise ValueError("Native reference BVH requires more than eight triangles")
    host_guard(len(vertices)*32+len(faces)*192)
    estimate=len(faces)*96+1024**3
    mark_profile_stage("geometry.original_bvh")
    check_device(vertices,estimate,"original reference BVH")
    bvh=cumesh.cuBVH(vertices,faces)
    check_active_budget()
    record("original_bvh",{"vertices":len(vertices),"faces":len(faces),
           "estimated_native_bytes":estimate,"policy":"all source triangles; no intermediate decimation"})
    return bvh


def refine_level(coords,offsets,bvh,center,scale,resolution,eps,expand,chunk=None):
    """Evaluate every child in original voxel-major order, store accepted rows on host.

    No full eightfold candidate tensor or all-point UDF buffer on GPU.
    """
    chunk=chunk_rows() if chunk is None else chunk
    if chunk<1:
        raise ValueError("Invalid remesh chunk size")
    if expand and chunk<8:
        raise ValueError("Child refinement requires at least eight query rows")
    step=chunk//8 if expand else chunk
    cell_size=scale/resolution
    if __package__:
        from .geometry_audit import host_guard
    else:
        from geometry_audit import host_guard
    host_guard(len(coords)*(8 if expand else 1)*12)
    pieces=[]
    count=0
    for start in range(0,len(coords),step):
        part=coords[start:start+step]
        if expand:
            part=(part[:,None,:]*2+offsets[None,:,:]).reshape(-1,3)
        pts=((part.float()+0.5)/resolution-0.5)*scale+center
        dist=bvh.unsigned_distance(pts)[0]
        if not bool(torch.isfinite(dist).all().item()):
            raise RuntimeError("Nonfinite native remesh distance")
        keep=part[(dist-eps).abs()<0.87*cell_size]
        pieces.append(keep.cpu())
        count+=len(keep)
        del part,pts,dist,keep
        check_active_budget()
    check_device(coords,count*12,"sparse grid selected rows")
    result=coords.new_empty((count,3))
    pos=0
    for part in pieces:
        result[pos:pos+len(part)].copy_(part)
        pos+=len(part)
    if pos!=count:
        raise RuntimeError("Sparse grid refinement count mismatch")
    return result


def corner_distances(grid_verts,bvh,center,scale,resolution,eps,chunk=None):
    chunk=chunk_rows() if chunk is None else chunk
    check_device(grid_verts,len(grid_verts)*4,"corner UDF output")
    out=torch.empty(len(grid_verts),dtype=torch.float32,device=grid_verts.device)
    for start in range(0,len(grid_verts),chunk):
        p=(grid_verts[start:start+chunk].float()/resolution-0.5)*scale+center
        d=bvh.unsigned_distance(p)[0]
        if not bool(torch.isfinite(d).all().item()):
            raise RuntimeError("Nonfinite grid-corner UDF")
        out[start:start+len(p)].copy_(d-eps)
        del p,d
        check_active_budget()
    return out


def quad_chunks(coords,directions,offsets,hashmap,lookup,resolution,chunk):
    for start in range(0,len(coords),chunk):
        signs=directions[start:start+chunk]
        mask=signs!=0
        neigh=(coords[start:start+chunk,None,None,:]+offsets)[mask]
        signs=signs[mask]
        inside=((neigh>=0)&(neigh<resolution)).all(dim=2).all(dim=1)
        neigh,signs=neigh[inside],signs[inside]
        if not len(neigh):
            continue
        keys=torch.cat((torch.zeros_like(neigh.reshape(-1,3)[:,:1]),neigh.reshape(-1,3)),dim=1)
        ids=lookup(*hashmap,keys,resolution,resolution,resolution).reshape(-1,4).int()
        valid=(ids!=-1).all(dim=1)
        ids=ids[valid]
        if len(ids) and not bool(((ids>=0)&(ids<len(coords))).all().item()):
            raise RuntimeError("Invalid remeshing quad index")
        yield ids,signs[valid]


def split_quads(v,quads,signs,tables):
    n1,p1,n2,p2=tables
    first=torch.where((signs==1).unsqueeze(1),quads[:,p1],quads[:,n1])
    second=torch.where((signs==1).unsqueeze(1),quads[:,p2],quads[:,n2])
    def score(t):
        # Original native rule, evaluated per triangle rather than allowing
        # torch.cross to choose the row dimension when a chunk has three rows.
        a=torch.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]],dim=1)
        b=torch.cross(v[t[:,2]]-v[t[:,1]],v[t[:,3]]-v[t[:,1]],dim=1)
        return (a*b).sum(dim=1).abs()
    return torch.where((score(first)>score(second)).unsqueeze(1),first,second).reshape(-1,3)


def assemble(coords,dual,directions,offsets,tables,hashmap,lookup,resolution,scale,center,chunk=None):
    """Two-pass exact ordered assembly. Only compact outputs are full-sized."""
    chunk=chunk_rows() if chunk is None else chunk
    used=torch.zeros(len(coords),dtype=torch.bool,device=coords.device)
    count=0
    for ids,_ in quad_chunks(coords,directions,offsets,hashmap,lookup,resolution,chunk):
        used[ids.reshape(-1).long()]=True
        count+=len(ids)
        check_active_budget()
    if not count:
        raise RuntimeError("Direct remesh produced no valid quads")
    unique=used.nonzero().flatten()
    check_device(coords,len(unique)*12+len(coords)*4+count*24,"compact remesh outputs")
    vertices=(dual[unique]/resolution-0.5)*scale+center
    mapping=torch.empty(len(coords),dtype=torch.int32,device=coords.device)
    mapping[unique]=torch.arange(len(unique),dtype=torch.int32,device=coords.device)
    del used,unique
    faces=coords.new_empty((2*count,3),dtype=torch.int32)
    pos=0
    for ids,signs in quad_chunks(coords,directions,offsets,hashmap,lookup,resolution,chunk):
        part=split_quads(vertices,mapping[ids],signs,tables)
        faces[pos:pos+len(part)].copy_(part)
        pos+=len(part)
        check_active_budget()
    if pos!=len(faces):
        raise RuntimeError("Remesh connectivity changed between passes")
    return vertices,faces


def project(vertices,reference_vertices,reference_faces,bvh,amount,chunk=None):
    if amount<=0:
        return vertices
    chunk=chunk_rows() if chunk is None else chunk
    for start in range(0,len(vertices),chunk):
        part=vertices[start:start+chunk]
        _,face_id,uvw=bvh.unsigned_distance(part,return_uvw=True)
        if not bool(((face_id>=0)&(face_id<len(reference_faces))).all().item()):
            raise RuntimeError("Invalid reference face during remesh projection")
        target=(reference_vertices[reference_faces[face_id.long()]]*uvw.unsqueeze(-1)).sum(dim=1)
        if not bool(torch.isfinite(target).all().item()):
            raise RuntimeError("Nonfinite reference projection")
        part.sub_(amount*(part-target))
        del part,face_id,uvw,target
        check_active_budget()
    return vertices


@torch.no_grad()
def direct_remesh(vertices,faces,center,scale,resolution,band=1,project_back=0,verbose=False,bvh=None):
    from cumesh import _C
    from cumesh.remeshing import _init_hashmap
    if bvh is None:
        raise ValueError("Direct remeshing requires the full original reference BVH")
    if vertices.dtype!=torch.float32 or faces.dtype!=torch.int32:
        raise ValueError("Unexpected source geometry dtype")
    eps=band*scale/resolution
    base=resolution
    while base>32:
        if base%2:
            raise ValueError("Resolution must support exact native octree subdivision")
        base//=2
    device=vertices.device
    axes=[torch.arange(base,device=device,dtype=torch.int32)]*3
    coords=torch.stack(torch.meshgrid(*axes,indexing="ij"),dim=-1).reshape(-1,3)
    offsets=torch.tensor([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,1],[1,0,1],[0,1,1],[1,1,1]],dtype=torch.int32,device=device)
    expand=False
    while True:
        mark_profile_stage("geometry.direct_grid_"+str(base))
        coords=refine_level(coords,offsets,bvh,center,scale,base,eps,expand)
        LOG.info("Direct remesh level %d: %d active cells",base,len(coords))
        if not len(coords):
            raise RuntimeError("Direct remesh has no active cells")
        if base==resolution:
            break
        base*=2
        expand=True
    mark_profile_stage("geometry.direct_corner_grid")
    check_device(coords,len(coords)*48,"native voxel hash and grid-corner workspace estimate")
    hv=_init_hashmap(resolution,2*len(coords),device)
    _C.hashmap_insert_3d_idx_as_val_cuda(*hv,torch.cat([torch.zeros_like(coords[:,:1]),coords],dim=1),resolution,resolution,resolution)
    grid_verts=_C.get_sparse_voxel_grid_active_vertices(*hv,coords.contiguous(),resolution,resolution,resolution)
    check_active_budget()
    mark_profile_stage("geometry.direct_corner_udf")
    distances=corner_distances(grid_verts,bvh,center,scale,resolution,eps)
    check_device(coords,len(grid_verts)*48+len(coords)*24,"native corner hash and dual contour workspace estimate")
    hg=_init_hashmap(resolution+1,2*len(grid_verts),device)
    _C.hashmap_insert_3d_idx_as_val_cuda(*hg,torch.cat([torch.zeros_like(grid_verts[:,:1]),grid_verts],dim=1),resolution+1,resolution+1,resolution+1)
    del grid_verts
    mark_profile_stage("geometry.direct_dual_contour")
    dual,signs=_C.simple_dual_contour(*hg,coords,distances,resolution+1,resolution+1,resolution+1)
    del hg,distances
    if coords.is_cuda:
        torch.cuda.empty_cache()
    check_active_budget()
    quad_offsets=torch.tensor([[[[0,0,0],[0,0,1],[0,1,1],[0,1,0]],
        [[0,0,0],[1,0,0],[1,0,1],[0,0,1]],[[0,0,0],[0,1,0],[1,1,0],[1,0,0]]]],dtype=torch.int32,device=device)
    tables=tuple(torch.tensor(x,dtype=torch.long,device=device) for x in
        ([0,1,2,0,2,3],[0,2,1,0,3,2],[0,1,3,3,1,2],[0,3,1,3,2,1]))
    mark_profile_stage("geometry.direct_connectivity")
    out_v,out_f=assemble(coords,dual,signs,quad_offsets,tables,hv,_C.hashmap_lookup_3d_cuda,resolution,scale,center)
    del coords,dual,signs,hv
    if vertices.is_cuda:
        torch.cuda.empty_cache()
    mark_profile_stage("geometry.direct_projection")
    project(out_v,vertices,faces,bvh,project_back)
    check_active_budget()
    LOG.info("Direct remesh result: %d vertices, %d faces",len(out_v),len(out_f))
    return out_v,out_f


@torch.no_grad()
def validate_native_remesh():
    """Compare stock and bounded remeshing on the installed native backend."""
    import cumesh
    import trimesh
    sample=trimesh.creation.icosphere(subdivisions=2,radius=.25)
    v=torch.as_tensor(sample.vertices.copy(),dtype=torch.float32,device="cuda")
    f=torch.as_tensor(sample.faces.copy(),dtype=torch.int32,device="cuda")
    center=torch.zeros(3,device="cuda")
    bvh=build_reference(v,f)
    options=dict(center=center,scale=1.0,resolution=32,band=1.0,project_back=.25,verbose=False,bvh=bvh)
    expected_v,expected_f=cumesh.remeshing.remesh_narrow_band_dc(v,f,**options)
    # Force many small chunks in the canary, independent of production chunk size.
    from unittest.mock import patch
    with patch.dict(os.environ,{"SPATIALA_REMESH_CHUNK_ROWS":"1024"}):
        actual_v,actual_f=direct_remesh(v,f,**options)
    torch.testing.assert_close(actual_v,expected_v,rtol=2e-6,atol=2e-7)
    if not torch.equal(actual_f,expected_f):
        raise RuntimeError("Direct remesh parity failed: connectivity changed")
    LOG.info("Direct remesh native parity PASSED: vertices=%d faces=%d",len(actual_v),len(actual_f))


def _candidate_values(name,default,lo,hi,limit):
    values=[float(v.strip()) for v in os.getenv(name,default).split(",") if v.strip()]
    if not 1<=len(values)<=limit or any(not lo<=v<=hi for v in values):
        raise ValueError(f"{name} must contain 1..{limit} finite values in [{lo},{hi}]")
    return list(dict.fromkeys(values))


def closest_reference_positions(vertices,reference_vertices,reference_faces,bvh):
    """One exact closest-point query per output vertex, reused across candidates."""
    check_device(vertices,vertices.numel()*vertices.element_size(),"projection target")
    targets=torch.empty_like(vertices)
    for start in range(0,len(vertices),chunk_rows()):
        part=vertices[start:start+chunk_rows()]
        _,idx,uvw=bvh.unsigned_distance(part,return_uvw=True)
        idx=idx.reshape(-1).long()
        if not bool(((idx>=0)&(idx<len(reference_faces))).all().item()):
            raise RuntimeError("Invalid closest point face index")
        dst=(reference_vertices[reference_faces[idx]]*uvw.unsqueeze(-1)).sum(dim=1)
        if not bool(torch.isfinite(dst).all().item()):
            raise RuntimeError("Nonfinite closest point")
        targets[start:start+len(part)].copy_(dst)
        del part,idx,uvw,dst
        check_active_budget()
    return targets


def interpolate_projection(base,targets,amount,chunk=None):
    """Each trial uses the same unprojected vertices, not successive projection."""
    if not 0<=amount<=1 or base.shape!=targets.shape:
        raise ValueError("Invalid projection trial")
    chunk=chunk_rows() if chunk is None else chunk
    check_device(base,base.numel()*base.element_size(),"projection candidate")
    candidate=torch.empty_like(base)
    for start in range(0,len(base),chunk):
        part=base[start:start+chunk]
        candidate[start:start+len(part)].copy_(part-amount*(part-targets[start:start+len(part)]))
    return candidate


@torch.no_grad()
def guarded_remesh(vertices,faces,center,scale,resolution,band=1,project_back=0,verbose=False,bvh=None):
    """Bounded surface-qualified search. Never relax the acceptance threshold.

    Band changes and projection are experimental reconstruction choices;
    every candidate is compared with the same original filled depth reference.
    The existing material BVH and source faces are not changed.
    """
    if __package__:
        from .geometry_audit import capture,record,accept_remesh_candidate
        from .geometry_quality import GeometryQualityError
    else:
        from geometry_audit import capture,record,accept_remesh_candidate
        from geometry_quality import GeometryQualityError
    # Prefer the exact requested parameters, then try partial projection
    # and a narrower band. Retain the requested resolution throughout.
    if not 0<band or not 0<=project_back<=1:
        raise ValueError("Invalid remesh band/projection")
    amounts=list(dict.fromkeys([float(project_back)]+_candidate_values(
        "SPATIALA_REMESH_PROJECTION_CANDIDATES","0.5,0.85,0.95",0,1,3)))
    ratios=list(dict.fromkeys([1.0]+_candidate_values(
        "SPATIALA_REMESH_BAND_RATIOS","0.75",0.5,1,2)))
    history=[]
    attempt=0
    review_enabled=os.getenv("SPATIALA_GEOMETRY_DISTANCE_REVIEW")=="1"
    if review_enabled and os.getenv("SPATIALA_GEOMETRY_GATE")!="1":
        raise RuntimeError("Distance review requires quarantine gate")
    best=None
    best_score=None
    for ratio in ratios:
        actual_band=band*ratio
        actual_scale=scale*(resolution+3*actual_band)/(resolution+3*band)
        base,out_faces=direct_remesh(vertices,faces,center,actual_scale,resolution,
            band=actual_band,project_back=0,verbose=verbose,bvh=bvh)
        targets=None
        for amount in amounts:
            attempt+=1
            mark_profile_stage("geometry.remesh_candidate_"+str(attempt))
            if amount==0:
                candidate=base
            else:
                if targets is None:
                    targets=closest_reference_positions(base,vertices,faces,bvh)
                candidate=interpolate_projection(base,targets,amount)
            name="E_candidate_"+str(attempt)
            stats=capture(name,candidate,out_faces)
            if stats is None:
                raise RuntimeError("Guarded remesh requires active audit")
            passed=bool(stats.get("surface_guard",{}).get("pass",False))
            history.append({"stage":name,"band":actual_band,"project_back":amount,
                            "vertices":len(candidate),"faces":len(out_faces),"pass":passed,
                            "surface_guard":stats.get("surface_guard")})
            record("remesh_candidates",history)
            LOG.info("Remesh candidate %d band=%g project=%g pass=%s",attempt,actual_band,amount,passed)
            if passed:
                record("selected_remesh",history[-1])
                accept_remesh_candidate(name)
                return candidate,out_faces
            if review_enabled and stats.get("surface_guard",{}).get("views"):
                views=list(stats["surface_guard"]["views"].values())
                # Prefer the smallest worst-view error, then total changes.
                score=(max(x["changed_fraction"] for x in views),
                       sum(x["inward_or_missing"]+x["outward_or_new"] for x in views))
                if best_score is None or score<best_score:
                    if __package__:
                        from .geometry_audit import host_guard
                    else:
                        from geometry_audit import host_guard
                    best=None
                    host_guard(candidate.numel()*candidate.element_size()+out_faces.numel()*out_faces.element_size())
                    best=(candidate.detach().cpu().clone(),out_faces.detach().cpu().clone(),dict(history[-1]))
                    best_score=score
            del candidate
            check_active_budget()
        del base,out_faces,targets
        if vertices.is_cuda:
            torch.cuda.empty_cache()
    if best is not None:
        if __package__:
            from .geometry_audit import measure_remesh_review
        else:
            from geometry_audit import measure_remesh_review
        cv,cf,info=best
        result=measure_remesh_review(info["stage"],cv.numpy(),cf.numpy(),bvh,len(faces))
        record("best_distance_review",{"stage":info["stage"],"band":info["band"],
               "project_back":info["project_back"],"result":result})
        LOG.info("Best remesh candidate %s bidirectional 3D review pass=%s",info["stage"],result["pass"])
        if result["pass"]:
            check_device(vertices,cv.numel()*cv.element_size()+cf.numel()*cf.element_size(),
                         "restore selected review candidate")
            out_v,out_f=cv.to(vertices.device),cf.to(faces.device)
            info["review_only"]=True
            info["distance_review"]=result
            record("selected_remesh",info)
            accept_remesh_candidate(info["stage"],review_only=True)
            return out_v,out_f
    raise GeometryQualityError("No bounded remesh candidate preserved the original surface; see E_candidate depth reports")
