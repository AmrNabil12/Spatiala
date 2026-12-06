"""Per-attempt, CPU-only geometry audit. No automatic surface edits."""
import contextvars
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from contextlib import contextmanager

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

if __package__:
    from .artifact_store import publish_json
    from .geometry_quality import assess, enforce
    from .geometry_guard import enabled as preserve_enabled, surface_metrics, setting
else:
    from artifact_store import publish_json
    from geometry_quality import assess, enforce
    from geometry_guard import enabled as preserve_enabled, surface_metrics, setting

_ACTIVE = contextvars.ContextVar("geometry_audit", default=None)
CHUNK = 262144
CAMERAS = {
    "pos_x": [[0,0,-1],[0,1,0],[1,0,0]],
    "neg_x": [[0,0,1],[0,1,0],[-1,0,0]],
    "pos_y": [[1,0,0],[0,0,-1],[0,1,0]],
    "neg_y": [[1,0,0],[0,0,1],[0,-1,0]],
    "pos_z": [[1,0,0],[0,1,0],[0,0,1]],
    "neg_z": [[-1,0,0],[0,1,0],[0,0,-1]],
}


def enabled():
    return os.getenv("SPATIALA_GEOMETRY_AUDIT") == "1" or os.getenv("SPATIALA_GEOMETRY_GATE") == "1"


def host_guard(nbytes):
    # A cgroup limit may be much smaller than the host's available RAM.
    limits = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1])*1024)
                break
    except OSError:
        pass
    for limit, used in (("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current"),
                        ("/sys/fs/cgroup/memory/memory.limit_in_bytes","/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            cap = Path(limit).read_text().strip()
            if cap != "max":
                limits.append(int(cap)-int(Path(used).read_text()))
        except (OSError,ValueError):
            pass
    if limits and min(limits) < nbytes+1024**3:
        raise RuntimeError(f"Geometry audit needs estimated {nbytes} host bytes plus 1 GiB reserve")


def as_numpy(a):
    if hasattr(a,"detach"):
        a = a.detach().cpu().numpy()
    return np.ascontiguousarray(a)


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a).reshape(-1)).cast("B")).hexdigest()


def topology(vertices, faces, *, weld=False, full=False):
    v, f = as_numpy(vertices), as_numpy(faces)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("Expected triangle mesh")
    if f.dtype.kind not in "iu" or len(v) >= 2**31:
        raise ValueError("Unsupported mesh indices")
    host_guard(len(v)*64 + len(f)*192)
    report = {"vertices":len(v), "faces":len(f), "vertex_sha256":digest(v), "face_sha256":digest(f),
              "weld":"exact_position" if weld else "index_topology",
              "nonfinite_vertices":int((~np.isfinite(v).all(axis=1)).sum()),
              "invalid_faces":int(((f<0)|(f>=len(v))).any(axis=1).sum())}
    if report["invalid_faces"] or report["nonfinite_vertices"]:
        return report, v, f
    if len(v):
        report["bounds"]=[v.min(axis=0).tolist(),v.max(axis=0).tolist()]
    if weld:
        v, inverse = np.unique(v,axis=0,return_inverse=True)
        f = inverse[f].astype(np.int32)
        report["welded_vertices"]=len(v)
    # Triangle validation and packed directed edge keys, bounded feature gathers.
    # Each edge: undirected endpoints in upper 63 bits; direction in low bit.
    keys = np.empty(3*len(f),dtype=np.uint64)
    degenerate=0
    for start in range(0,len(f),CHUNK):
        t=f[start:start+CHUNK]
        a,b,c=t.T
        va,vb,vc=v[a],v[b],v[c]
        bad=(a==b)|(b==c)|(c==a)|(~np.any(np.cross(vb-va,vc-va)!=0,axis=1))
        degenerate += int(bad.sum())
        for j,(u,w) in enumerate(((a,b),(b,c),(c,a))):
            lo=np.minimum(u,w).astype(np.uint64)
            hi=np.maximum(u,w).astype(np.uint64)
            keys[3*start+j:3*(start+len(t)):3]=(lo<<32)|(hi<<1)|(u>w)
    report["degenerate_faces"]=degenerate
    keys.sort()
    undirected, first, counts=np.unique(keys>>1,return_index=True,return_counts=True)
    paired=first[counts==2]
    report["inconsistent_winding_edges"]=int((keys[paired]==keys[paired+1]).sum())
    report["nonmanifold_edges"]=int((counts>2).sum())
    boundary=undirected[counts==1]
    report["boundary_edges"]=len(boundary)
    del keys, first, counts, paired
    # Boundary graph only: compact vertex IDs; never densify adjacency.
    if len(boundary):
        ends=np.column_stack((boundary>>31,boundary & np.uint64(0x7fffffff))).astype(np.int64)
        ids, inv=np.unique(ends,return_inverse=True)
        local=inv.reshape(-1,2)
        degree=np.bincount(local.ravel(),minlength=len(ids))
        graph=sparse.coo_matrix((np.ones(len(local),dtype=np.uint8),(local[:,0],local[:,1])),shape=(len(ids),len(ids))).tocsr()
        num,labels=connected_components(graph,directed=False)
        lengths=np.linalg.norm(v[ends[:,0]].astype(np.float64)-v[ends[:,1]],axis=1)
        perimeter=np.bincount(labels[local[:,0]],weights=lengths,minlength=num)
        branched=np.bincount(labels,weights=(degree!=2),minlength=num)>0
        order=np.argsort(-perimeter)[:64]
        report.update(boundary_components=int(num),simple_loops=int((~branched).sum()),
                      branched_components=int(branched.sum()),boundary_perimeter=float(perimeter.sum()))
        rims=[]
        for i in order:
            pts=v[ids[labels==i]]
            rims.append({"perimeter":float(perimeter[i]),"simple_loop":bool(not branched[i]),
                         "vertices":len(pts),"centroid":pts.mean(axis=0,dtype=np.float64).tolist(),
                         "bounds":[pts.min(axis=0).tolist(),pts.max(axis=0).tolist()]})
        report["largest_boundaries"]=rims
    else:
        report.update(boundary_components=0,simple_loops=0,branched_components=0,boundary_perimeter=0.0,largest_boundaries=[])
    if full:
        # Exact duplicates ignoring winding; final mesh only (bounded by host guard).
        report["duplicate_faces"]=int(len(f)-len(np.unique(np.sort(f,axis=1),axis=0)))
        used=np.unique(f)
        if len(used):
            e0=(undirected>>31).astype(np.int64)
            e1=(undirected & np.uint64(0x7fffffff)).astype(np.int64)
            adj=sparse.coo_matrix((np.ones(len(e0),dtype=np.uint8),(np.searchsorted(used,e0),np.searchsorted(used,e1))),shape=(len(used),len(used))).tocsr()
            num,labels=connected_components(adj,directed=False)
            report["connected_components"]=int(num)
            report["largest_component_vertices"]=int(np.bincount(labels).max())
        else:
            report["connected_components"]=0
    else:
        report["duplicate_faces"]=None
        report["connected_components"]=None
    return report,v,f


def rasterize(v,f,size):
    lib=ctypes.CDLL(str(Path(__file__).with_name("geometry_raster.so")))
    fn=lib.spatiala_depth
    fp=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
    ip=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    fn.argtypes=[fp,ctypes.c_int64,ip,ctypes.c_int64,fp,ctypes.c_int,fp,fp]
    fn.restype=ctypes.c_int
    v=np.ascontiguousarray(v,dtype=np.float32)
    f=np.ascontiguousarray(f,dtype=np.int32)
    results={}
    for name,matrix in CAMERAS.items():
        depth=np.full((size,size),-np.inf,dtype=np.float32)
        front=depth.copy()
        if fn(v,len(v),f,len(f),np.array(matrix,dtype=np.float32),size,depth,front):
            raise RuntimeError("CPU geometry raster failed")
        results[name]=depth
        results[name+"_front"]=front
    return results


def compare_depth(old,new):
    result={}
    for name in CAMERAS:
        a,b=old[name],new[name]
        ma,mb=np.isfinite(a),np.isfinite(b)
        common=ma&mb
        delta=np.abs(a[common]-b[common])
        result[name]={"lost_hits":int((ma&~mb).sum()),"new_hits":int((~ma&mb).sum()),
                      "common_hits":int(common.sum()),
                      "depth_abs_p95":float(np.percentile(delta,95)) if len(delta) else None,
                      "depth_abs_max":float(delta.max()) if len(delta) else None}
    return result


class Audit:
    def __init__(self,directory,metadata,headroom=None):
        self.directory=Path(directory)
        self.headroom=headroom
        self.report={"schema_version":1,"metadata":metadata,"stages":{},
                     "cameras":CAMERAS,"ortho_world_bounds":[-0.6,0.6],
                     "status":"IN_PROGRESS","experiments":{}}
        self.size=int(os.getenv("SPATIALA_GEOMETRY_VIEW_SIZE","512"))
        if not 128<=self.size<=1024:
            raise ValueError("Geometry view size must be 128..1024")
        self.report["view_size"]=self.size
        self.previous=None
        self.previous_name=None
        self.final_reference=None
        self.remesh_reference=None
        self.source_reference=None
        self.review_reference_bvh=None
        self.review_source_face_count=None
        self.review_remesh_geometry=None
        self.review_remesh_bvh=None

    def save(self):
        publish_json(self.directory/"geometry-quality.json",self.report)

    def capture(self,stage,vertices,faces,*,weld=False):
        if stage in self.report["stages"]:
            raise RuntimeError("Unexpected duplicate audit stage "+stage)
        started=time.monotonic()
        # Huge early meshes need first-hit surface evidence, not repeated
        # multi-hundred-million edge sorts. Final checks remain exhaustive.
        light=(os.getenv("SPATIALA_GEOMETRY_AUDIT_LEVEL")=="surface"
               and (len(faces)>20_000_000 or stage.startswith(("F_progress_","E_candidate_")))
               and stage not in ("F_final_simplify","G_glb"))
        host_guard(len(vertices)*64 + len(faces)*(24 if light else 192))
        v,f=as_numpy(vertices),as_numpy(faces)
        if light:
            stats={"vertices":len(v),"faces":len(f),"vertex_sha256":digest(v),"face_sha256":digest(f),
                   "nonfinite_vertices":int((~np.isfinite(v).all(axis=1)).sum()),
                   "invalid_faces":sum(int(((f[s:s+CHUNK]<0)|(f[s:s+CHUNK]>=len(v))).any(axis=1).sum())
                                       for s in range(0,len(f),CHUNK)),
                   "topology_audit":"skipped_large_intermediate_surface_mode"}
        else:
            stats,v,f=topology(v,f,weld=weld,full=stage in ("F_final_simplify","G_glb"))
        stats["raster_file"]=None
        if not stats["invalid_faces"] and not stats["nonfinite_vertices"]:
            rays=rasterize(v,f,self.size)
            if self.headroom:
                self.headroom(2*1024**3+sum(a.nbytes for a in rays.values()))
            filename=stage+"-depth.npz"
            np.savez_compressed(self.directory/filename,**rays)
            stats["raster_file"]=filename
            stats["ray_hits"]={k:int(np.isfinite(a).sum()) for k,a in rays.items()}
            if self.previous is not None:
                stats["compared_to"]=self.previous_name
                stats["ray_changes"]=compare_depth(self.previous,rays)
            if stage=="B_filled":
                self.final_reference=rays
            if stage=="D_export_fill":
                self.source_reference=rays
            if stage=="E_remesh":
                self.remesh_reference=rays
            if stage=="G_glb" and self.final_reference is not None:
                stats["compared_to_filled"]=compare_depth(self.final_reference,rays)
            if preserve_enabled() and self.final_reference is not None and stage not in ("B_filled",):
                resolution=self.report["metadata"].get("decoded_resolution")
                if not resolution:
                    resolution=self.report["experiments"].get("geometry_resolution")
                if not resolution:
                    raise RuntimeError("Quality preservation requires decoded resolution")
                stats["surface_guard"]=surface_metrics(self.final_reference,rays,1/float(resolution),
                    max_voxels=setting("SPATIALA_SURFACE_MAX_VOXELS",6,float,1,32),
                    max_fraction=setting("SPATIALA_SURFACE_MAX_FRACTION",.005,float,0,.05),
                    max_region=setting("SPATIALA_SURFACE_MAX_REGION",24,int,1,1024))
            if preserve_enabled() and self.remesh_reference is not None and (stage in ("F_final_simplify","G_glb") or stage.startswith("F_progress_")):
                res=self.report["metadata"].get("decoded_resolution") or self.report["experiments"]["geometry_resolution"]
                stats["relative_to_remesh"]=surface_metrics(self.remesh_reference,rays,1/float(res),
                    max_voxels=setting("SPATIALA_SURFACE_MAX_VOXELS",6,float,1,32),
                    max_fraction=setting("SPATIALA_SURFACE_MAX_FRACTION",.005,float,0,.05),
                    max_region=setting("SPATIALA_SURFACE_MAX_REGION",24,int,1,1024))
            if (self.review_reference_bvh is not None and
                    (stage.startswith("F_progress_") or stage in ("F_final_simplify","G_glb","F_best_accepted"))):
                self.review_final_stage(stats,rays,v,f)
            self.previous,self.previous_name=rays,stage
        stats["audit_seconds"]=time.monotonic()-started
        self.report["stages"][stage]=stats
        self.save()
        # Abort an early destructive simplification before building its BVH.
        if (preserve_enabled() and stage in ("C_initial_simplify","D_export_fill")
                and not stats.get("surface_guard",{}).get("pass",False)):
            if __package__:
                from .geometry_quality import GeometryQualityError
            else:
                from geometry_quality import GeometryQualityError
            raise GeometryQualityError(stage+" failed surface preservation; see geometry-quality.json")
        return stats

    def review_final_stage(self,stats,rays,vertices,faces):
        """Review both immutable references; retain all strict ray failures."""
        if os.getenv("SPATIALA_GEOMETRY_GATE")!="1":
            raise RuntimeError("Final distance review requires quarantine")
        if __package__:
            from .surface_distance import (compare_visible_surfaces,CandidateDistances,
                                           native_distance,build_review_bvh)
        else:
            from surface_distance import (compare_visible_surfaces,CandidateDistances,
                                          native_distance,build_review_bvh)
        resolution=self.report["metadata"].get("decoded_resolution") or self.report["experiments"]["geometry_resolution"]
        limits=dict(max_voxels=setting("SPATIALA_SURFACE_MAX_VOXELS",6,float,1,32),
                    max_fraction=setting("SPATIALA_SURFACE_MAX_FRACTION",.005,float,0,.05),
                    max_region=setting("SPATIALA_SURFACE_MAX_REGION",24,int,1,1024))
        candidate=CandidateDistances(vertices,faces)
        def original(points):
            return native_distance(self.review_reference_bvh,points,self.review_source_face_count)
        def remesh(points):
            if self.review_remesh_geometry is None:
                raise RuntimeError("Missing immutable remeshed reference geometry")
            rv,rf=self.review_remesh_geometry
            if self.review_remesh_bvh is None:
                self.review_remesh_bvh=build_review_bvh(rv,rf,"geometry.review_remesh_reference_bvh")
            return native_distance(self.review_remesh_bvh,points,len(rf))
        def compare(ref,query):
            # A passing upper bound needs no additional native BVH build.
            # A failing upper bound is inconclusive, so resolve every residual.
            args=(ref,rays,CAMERAS,1/float(resolution))
            upper=compare_visible_surfaces(*args,source_distance=query,candidate_distance=candidate,
                                           conservative_only=True,**limits)
            if upper["pass"]:
                return upper
            result=compare_visible_surfaces(*args,source_distance=query,candidate_distance=candidate,**limits)
            result["point_only_upper_bound_pass"]=False
            return result
        try:
            if not stats.get("relative_to_remesh",{}).get("pass",False):
                stats["remesh_distance_review"]=compare(self.remesh_reference,remesh)
            # Do not pay for another comparison on a rejected progressive batch.
            if (stats.get("relative_to_remesh",{}).get("pass",False)
                    or stats.get("remesh_distance_review",{}).get("pass",False)
                    or not self.previous_name
                    or not stats.get("relative_to_remesh")):
                if not stats.get("surface_guard",{}).get("pass",False):
                    stats["distance_review"]=compare(self.source_reference,original)
            stats["review_candidate_bvh_built"]=candidate.bvh is not None
        finally:
            candidate.close()

    def distance_review(self,rays,vertices,faces):
        if self.review_reference_bvh is None or self.source_reference is None:
            raise RuntimeError("Missing review source BVH")
        if __package__:
            from .surface_distance import compare_native
        else:
            from surface_distance import compare_native
        resolution=self.report["metadata"].get("decoded_resolution") or self.report["experiments"]["geometry_resolution"]
        return compare_native(self.source_reference,rays,CAMERAS,1/float(resolution),
            self.review_reference_bvh,self.review_source_face_count,vertices,faces,
            max_voxels=setting("SPATIALA_SURFACE_MAX_VOXELS",6,float,1,32),
            max_fraction=setting("SPATIALA_SURFACE_MAX_FRACTION",.005,float,0,.05),
            max_region=setting("SPATIALA_SURFACE_MAX_REGION",24,int,1,1024))

    def checkpoint(self,mesh,params):
        if os.getenv("SPATIALA_GEOMETRY_CHECKPOINT")!="1":
            return
        arrays={k:getattr(mesh,k) for k in ("vertices","faces","coords","attrs")}
        needed=sum(a.numel()*a.element_size() for a in arrays.values())
        if self.headroom is None:
            raise RuntimeError("Persistent checkpoint requires quota guard")
        self.headroom(needed+2*1024**3+1024**2)
        folder=self.directory/"frozen-export"
        folder.mkdir(exist_ok=False)
        for k,a in arrays.items():
            np.save(folder/(k+".npy"),as_numpy(a),allow_pickle=False)
        info={"voxel_size":float(mesh.voxel_size),"layout":{k:[v.start,v.stop,v.step] for k,v in mesh.layout.items()},
              "params":params.model_dump(),"bytes":needed,
              "hashes":{k:digest(np.load(folder/(k+".npy"),mmap_mode="r")) for k in arrays}}
        publish_json(folder/"metadata.json",info)
        self.report["checkpoint"]="frozen-export"
        self.save()

    def glb(self,path):
        import trimesh
        scene=trimesh.load(str(path),force="scene",process=False)
        vertices,faces=[],[]
        offset=0
        for node in scene.graph.nodes_geometry:
            transform,name=scene.graph[node]
            geom=scene.geometry[name]
            v=trimesh.transform_points(geom.vertices,transform)
            # Undo exporter (x,y,z)->(x,z,-y) for same-camera comparisons.
            v=v[:,[0,2,1]].copy()
            v[:,1]*=-1
            f=np.asarray(geom.faces,dtype=np.int64)
            if (f<0).any() or (f>=len(v)).any():
                raise RuntimeError("Invalid GLB primitive indices")
            if np.linalg.det(transform[:3,:3])<0:
                f=f[:,::-1]
            vertices.append(v)
            faces.append(f+offset)
            offset+=len(v)
        if not vertices:
            raise RuntimeError("No triangle geometry in exported GLB")
        self.capture("G_glb",np.concatenate(vertices),np.concatenate(faces),weld=True)

    def finish(self,device_report=None):
        result=assess(self.report["stages"],require_closed=os.getenv("SPATIALA_GEOMETRY_REQUIRE_CLOSED")=="1")
        if preserve_enabled():
            for stage in ("C_initial_simplify","D_export_fill","E_remesh","F_final_simplify","G_glb"):
                if stage=="E_remesh" and not self.report["metadata"].get("params",{}).get("remesh"):
                    continue
                if not self.report["stages"].get(stage,{}).get("surface_guard",{}).get("pass",False):
                    result["failures"].append("surface preservation failed or missing: "+stage)
                    result["structural_pass"]=False
            for stage in ("F_final_simplify","G_glb"):
                if not self.report["stages"].get(stage,{}).get("relative_to_remesh",{}).get("pass",False):
                    result["failures"].append("remeshed surface preservation failed or missing: "+stage)
                    result["structural_pass"]=False
        if self.report["metadata"].get("params",{}).get("remesh") and "E_remesh" not in self.report["stages"]:
            result["structural_pass"]=False
            result["failures"].append("missing E_remesh")
        self.report.update(result,status="REVIEW_REQUIRED" if result["structural_pass"] else "FAILED_QUALITY",device_memory=device_report)
        self.save()
        return result


@contextmanager
def session(directory,metadata,headroom):
    if not enabled():
        yield None
        return
    a=Audit(directory,metadata,headroom)
    token=_ACTIVE.set(a)
    a.save()
    try:
        yield a
    except Exception as exc:
        if __package__:
            from .geometry_quality import GeometryQualityError
        else:
            from geometry_quality import GeometryQualityError
        a.report.update(status="FAILED_QUALITY" if isinstance(exc,GeometryQualityError) else "AUDIT_FAILED",
                        error=str(exc)[:2000])
        a.save()
        raise
    finally:
        _ACTIVE.reset(token)


def capture(stage,vertices,faces):
    a=_ACTIVE.get()
    if a is not None:
        return a.capture(stage,vertices,faces)
    return None


def checkpoint(mesh,params):
    a=_ACTIVE.get()
    if a is not None:
        a.checkpoint(mesh,params)


def active():
    return _ACTIVE.get() is not None


def record(name,value):
    a=_ACTIVE.get()
    if a is not None:
        a.report["experiments"][name]=value
        a.save()


def progress_result(stage,vertices,faces):
    """Cumulative checks against both references, never a moving baseline."""
    a=_ACTIVE.get()
    if a is None or a.remesh_reference is None:
        raise RuntimeError("Missing progressive geometry audit/reference")
    stats=a.capture(stage,vertices,faces)
    return progression_decision(stats,review_allowed=(a.review_reference_bvh is not None
                                and os.getenv("SPATIALA_GEOMETRY_GATE")=="1"))


def progression_decision(stats,*,review_allowed=False):
    original_ok=stats.get("surface_guard",{}).get("pass",False)
    remesh_ok=stats.get("relative_to_remesh",{}).get("pass",False)
    original_3d=review_allowed and stats.get("distance_review",{}).get("pass",False)
    remesh_3d=review_allowed and stats.get("remesh_distance_review",{}).get("pass",False)
    return {"pass":bool((original_ok or original_3d) and (remesh_ok or remesh_3d)),
            "relative_to_remesh":stats.get("relative_to_remesh"),
            "relative_to_original":stats.get("surface_guard"),
            "distance_review":stats.get("distance_review"),
            "remesh_distance_review":stats.get("remesh_distance_review"),
            "review_only":bool((original_3d and not original_ok) or (remesh_3d and not remesh_ok))}


def validate_progress(stage,vertices,faces):
    result=progress_result(stage,vertices,faces)
    if not result["pass"]:
        if __package__:
            from .geometry_quality import GeometryQualityError
        else:
            from geometry_quality import GeometryQualityError
        raise GeometryQualityError(stage+" lost surface during final simplification")


def accept_remesh_candidate(stage,*,review_only=False):
    """Promote an already measured passing candidate without a second raster."""
    import copy
    a=_ACTIVE.get()
    if a is None or "E_remesh" in a.report["stages"]:
        raise RuntimeError("Invalid remesh candidate promotion")
    stats=a.report["stages"][stage]
    if not stats.get("surface_guard",{}).get("pass",False):
        if not (review_only and os.getenv("SPATIALA_GEOMETRY_GATE")=="1"
                and a.review_reference_bvh is not None
                and stats.get("distance_review",{}).get("pass",False)):
            raise RuntimeError("Cannot promote a failed remesh candidate")
        a.report["experiments"]["distance_review_only"]=True
    filename=stats["raster_file"]
    with np.load(a.directory/filename,allow_pickle=False) as data:
        rays={k:data[k] for k in data.files}
    a.remesh_reference=rays
    a.previous,a.previous_name=rays,"E_remesh"
    a.report["stages"]["E_remesh"]=copy.deepcopy(stats)
    a.report["stages"]["E_remesh"]["candidate_stage"]=stage
    a.save()



def measure_remesh_review(stage,vertices,faces,source_bvh,source_face_count):
    """Only enable alternative evidence for a quarantined candidate.

    Require identical B and D depth samples, so comparing against the
    cleaned source cannot silently compound a previous surface error.
    """
    a=_ACTIVE.get()
    if a is None or os.getenv("SPATIALA_GEOMETRY_GATE")!="1":
        raise RuntimeError("Distance review requires the strict quarantine gate")
    if a.source_reference is None or a.final_reference is None:
        raise RuntimeError("Missing B or D reference")
    if any(not np.array_equal(a.source_reference[k],a.final_reference[k]) for k in CAMERAS):
        raise RuntimeError("B/D visible reference changed; cannot substitute cleaned source for review")
    stats=a.report["stages"][stage]
    with np.load(a.directory/stats["raster_file"],allow_pickle=False) as data:
        rays={k:data[k] for k in data.files}
    a.review_reference_bvh=source_bvh
    a.review_source_face_count=source_face_count
    try:
        result=a.distance_review(rays,vertices,faces)
        stats["distance_review"]=result
        if result["pass"]:
            # The selected candidate is already a private immutable CPU snapshot.
            # Hold it for lazy E-reference BVH rebuild after UV baking.
            a.review_remesh_geometry=(np.ascontiguousarray(vertices,dtype=np.float32),
                                      np.ascontiguousarray(faces,dtype=np.int32))
            a.review_remesh_geometry[0].setflags(write=False)
            a.review_remesh_geometry[1].setflags(write=False)
        a.save()
        return result
    finally:
        # Keep the original BVH only for an explicitly selected review path.
        if not stats.get("distance_review",{}).get("pass",False):
            a.review_reference_bvh=None
            a.review_source_face_count=None


def release_remesh_review_bvh():
    """Do not carry the extra E-reference native allocation through UV baking."""
    a=_ACTIVE.get()
    if a is not None:
        a.review_remesh_bvh=None
