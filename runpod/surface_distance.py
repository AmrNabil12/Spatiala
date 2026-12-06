"""Review-only visible-surface correspondence with actual triangle distance witnesses.

The original ray guard stays authoritative for strict qualification. This
additional measurement separates changes in visibility from 3D displacement.
It is not a full Hausdorff, manifoldness or semantic quality certificate.
"""
import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree


def world_points(depth,mask,camera):
    """Inverse of geometry_raster.cpp pixel-center orthographic projection."""
    if depth.ndim!=2 or depth.shape[0]!=depth.shape[1] or depth.shape!=mask.shape:
        raise ValueError("Invalid square depth image")
    y,x=np.nonzero(mask)
    n=depth.shape[0]
    points=np.column_stack(((x+.5)*1.2/n-.6,.6-(y+.5)*1.2/n,depth[mask]))
    return points@np.asarray(camera,dtype=np.float64)


def visible_tree(rays,cameras):
    pts=np.concatenate([world_points(rays[k],np.isfinite(rays[k]),cam) for k,cam in cameras.items()])
    if not len(pts) or not np.isfinite(pts).all():
        raise ValueError("Empty or invalid surface sample cloud")
    return cKDTree(pts)


def largest_region(mask):
    ids,n=label(mask,structure=np.ones((3,3),dtype=np.uint8))
    return int(np.bincount(ids.ravel())[1:].max()) if n else 0


def compare_visible_surfaces(reference,candidate,cameras,voxel_size,*,
                             source_distance,candidate_distance,
                             max_voxels=6,max_fraction=.005,max_region=24,
                             conservative_only=False):
    """For changed rays, require nearby actual geometry in both directions.

    An unchanged pixel is itself a witness. Changed hits first search the
    opposite visible point cloud (an actual triangle sample), then query the
    opposite full BVH for every still-unmatched point. Counts remain in
    the originating camera's pixel grid. No tolerance increase, no
    interpolation across empty pixels, no averaging away connected defects.
    """
    tol=max_voxels*voxel_size
    if not np.isfinite(tol) or tol<=0:
        raise ValueError("Invalid distance tolerance")
    ref_tree=visible_tree(reference,cameras)
    cand_tree=visible_tree(candidate,cameras)
    result={}
    def unmatched(depth,mask,cam,tree,query):
        points=world_points(depth,mask,cam)
        bad=np.zeros_like(mask)
        if not len(points):
            return bad,{"changed_hits":0,"point_witnesses":0,"triangle_queries":0,"unmatched":0}
        approx,_=tree.query(points,distance_upper_bound=tol)
        needed=~np.isfinite(approx)
        failures=np.zeros(len(points),dtype=bool)
        if conservative_only:
            # Treat every point without a visible witness as a failure.
            # This is an upper bound on unmatched samples, not an estimate.
            failures[needed]=True
        elif needed.any():
            d=np.asarray(query(points[needed]),dtype=np.float64).reshape(-1)
            if len(d)!=int(needed.sum()) or not np.isfinite(d).all() or (d<0).any():
                raise RuntimeError("Invalid native triangle-distance response")
            failures[needed]=d>tol
        bad[mask]=failures
        return bad,{"changed_hits":len(points),"point_witnesses":int((~needed).sum()),
                    "triangle_queries":0 if conservative_only else int(needed.sum()),
                    "unmatched":int(failures.sum())}
    for key,cam in cameras.items():
        a,b=reference[key],candidate[key]
        if a.shape!=b.shape:
            raise ValueError("Camera shape mismatch")
        if np.isnan(a).any() or np.isnan(b).any() or np.isposinf(a).any() or np.isposinf(b).any():
            raise ValueError("Invalid depth sample")
        ma,mb=np.isfinite(a),np.isfinite(b)
        common=ma&mb
        delta=np.zeros_like(a,dtype=np.float64)
        np.subtract(a,b,where=common,out=delta)
        changed=~common|(np.abs(delta)>tol)
        missing,r=unmatched(a,ma&changed,cam,cand_tree,candidate_distance)
        extra,c=unmatched(b,mb&changed,cam,ref_tree,source_distance)
        count=int((ma|mb).sum())
        bad=int((missing|extra).sum())
        fraction=bad/max(count,1)
        biggest=max(largest_region(missing),largest_region(extra))
        good=bool(ma.any() and mb.any() and fraction<=max_fraction and biggest<=max_region)
        result[key]={"reference_to_candidate":r,"candidate_to_reference":c,
                     "unmatched_fraction":fraction,"largest_unmatched_region":biggest,
                     "pass":good}
    return {"pass":bool(result and all(r["pass"] for r in result.values())),
            "tolerance_world":tol,"max_fraction":max_fraction,"max_region_pixels":max_region,
            "views":result,"conservative_upper_bound":bool(conservative_only),
            "scope":"six-view visible samples; both directions; not whole-surface or topology proof"}


def native_distance(bvh,points,face_count,chunk=131072):
    import torch
    if __package__:
        from .device_memory import check_active_budget
    else:
        from device_memory import check_active_budget
    out=[]
    for start in range(0,len(points),chunk):
        p=torch.as_tensor(np.ascontiguousarray(points[start:start+chunk],dtype=np.float32),device="cuda")
        d,idx,_=bvh.unsigned_distance(p)
        if not bool(((idx>=0)&(idx<face_count)).all().item()):
            raise RuntimeError("Invalid native distance face index")
        out.append(d.detach().cpu().numpy())
        del p,d,idx
        check_active_budget()
    return np.concatenate(out) if out else np.empty(0,dtype=np.float32)


def build_review_bvh(vertices,faces,stage="geometry.review_candidate_bvh"):
    import cumesh
    if __package__:
        from .geometry_audit import host_guard
        from .device_memory import require_workspace,check_active_budget,mark_profile_stage
    else:
        from geometry_audit import host_guard
        from device_memory import require_workspace,check_active_budget,mark_profile_stage
    if len(faces)<=8:
        raise RuntimeError("Too few faces for native review BVH")
    host_guard(len(vertices)*32+len(faces)*192)
    require_workspace(len(faces)*96+1024**3,stage)
    mark_profile_stage(stage)
    result=cumesh.cuBVH(np.ascontiguousarray(vertices,dtype=np.float32),
                        np.ascontiguousarray(faces,dtype=np.int32)) if isinstance(vertices,np.ndarray) else cumesh.cuBVH(vertices,faces)
    check_active_budget()
    return result


class CandidateDistances:
    """One lazy candidate BVH per checkpoint, shared across both references."""
    def __init__(self,vertices,faces):
        self.vertices,self.faces=vertices,faces
        self.bvh=None
    def __call__(self,points):
        if self.bvh is None:
            self.bvh=build_review_bvh(self.vertices,self.faces)
        return native_distance(self.bvh,points,len(self.faces))
    def close(self):
        self.bvh=None


def compare_native(reference,candidate,cameras,voxel_size,source_bvh,source_face_count,
                   vertices,faces,**limits):
    """Reuse the original BVH and lazily build one temporary candidate BVH."""
    distances=CandidateDistances(vertices,faces)
    try:
        result=compare_visible_surfaces(reference,candidate,cameras,voxel_size,
            source_distance=lambda points:native_distance(source_bvh,points,source_face_count),
            candidate_distance=distances,**limits)
        result["candidate_bvh_built"]=distances.bvh is not None
        return result
    finally:
        distances.close()
