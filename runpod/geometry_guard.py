"""Experimental quality-first geometry path. No unbounded cost escalation.

CuMesh's native QEM uses boundary information and normal-flip checks. We
bound its cost schedule and verify multi-view geometry; this is not a
mathematical topology-preserving edge-collapse/link-condition implementation.
"""
import logging
import math
import os

import numpy as np
from scipy.ndimage import label

if __package__:
    from .geometry_quality import GeometryQualityError
else:
    from geometry_quality import GeometryQualityError

LOG = logging.getLogger(__name__)


def enabled():
    return os.getenv("SPATIALA_GEOMETRY_PRESERVE") == "1"


def setting(name, default, cast, lo, hi):
    val = cast(os.getenv(name,str(default)))
    if not math.isfinite(val) or not lo <= val <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}]")
    return val


def initial_target():
    return setting("SPATIALA_INITIAL_FACE_TARGET",33554432,int,2000000,67108864)


def surface_metrics(reference, candidate, voxel_size, *, max_voxels=6, max_fraction=.005, max_region=24):
    """Symmetric first-hit depth loss/gain; no background averaging.

    Six fixed projections are a regression signal, not a proof of 3D fidelity.
    Disconnected pixel changes and contiguous changes are both constrained.
    """
    tol = max_voxels * voxel_size
    metrics={}
    passed=True
    for name in reference:
        if name.endswith("_front"):
            continue
        a,b=reference[name],candidate[name]
        if a.shape != b.shape:
            raise ValueError("Geometry camera shape changed")
        ma,mb=np.isfinite(a),np.isfinite(b)
        common=ma&mb
        inward=ma&~mb
        outward=mb&~ma
        delta=np.zeros(a.shape,dtype=np.float32)
        np.subtract(a,b,out=delta,where=common)
        inward |= common & (delta>tol)
        outward |= common & (delta< -tol)
        def region(mask):
            ids,n=label(mask,structure=np.ones((3,3),dtype=np.uint8))
            return int(np.bincount(ids.ravel())[1:].max()) if n else 0
        count=int((ma|mb).sum())
        bad=int((inward|outward).sum())
        biggest=max(region(inward),region(outward))
        frac=bad/max(count,1)
        good=count>0 and frac<=max_fraction and biggest<=max_region
        passed &= good
        metrics[name]={"reference_hits":int(ma.sum()),"candidate_hits":int(mb.sum()),
                       "inward_or_missing":int(inward.sum()),"outward_or_new":int(outward.sum()),
                       "changed_fraction":frac,"largest_changed_region":biggest,
                       "pass":bool(good)}
    return {"pass":bool(passed and metrics),"tolerance_world":tol,"max_voxels":max_voxels,
            "max_fraction":max_fraction,"max_region_pixels":max_region,"views":metrics}


def exact_cleanup(vertices, faces):
    """Remove only exact redundant or zero-area triangles, preserve all other surfaces.

    No tolerance welding, component removal, hole closing, smoothing or
    arbitrary non-manifold face deletion. Return compact indexed geometry.
    """
    v=np.asarray(vertices)
    f=np.asarray(faces)
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in "iu":
        raise ValueError("Expected triangle mesh")
    if not np.isfinite(v).all() or (f<0).any() or (f>=len(v)).any():
        raise GeometryQualityError("Invalid/nonfinite mesh before cleanup")
    if len(v)>=2**31:
        raise ValueError("Mesh exceeds int32 vertex capacity")
    # UVs do not exist yet, so exact-position weld cannot corrupt UV seams.
    u,inv=np.unique(v,axis=0,return_inverse=True)
    f=inv[f].astype(np.int32)
    keep=np.empty(len(f),dtype=bool)
    for start in range(0,len(f),262144):
        t=f[start:start+262144]
        a,b,c=u[t[:,0]].astype(np.float64),u[t[:,1]].astype(np.float64),u[t[:,2]].astype(np.float64)
        keep[start:start+len(t)]=np.any(np.cross(b-a,c-a)!=0,axis=1)
    degenerate=int((~keep).sum())
    f=f[keep]
    _,first=np.unique(np.sort(f,axis=1),axis=0,return_index=True)
    duplicate=len(f)-len(first)
    f=f[np.sort(first)]
    used=np.unique(f)
    if not len(f):
        raise GeometryQualityError("Cleanup removed all triangles")
    result=(np.ascontiguousarray(u[used]),np.searchsorted(used,f).astype(np.int32))
    return result[0], result[1], {"exact_welded_vertices":len(v)-len(u),"removed_degenerate":degenerate,
                     "removed_duplicate":int(duplicate),"remaining_faces":len(f)}


def native_guard():
    """Reject an observed budget overrun at native operation boundaries."""
    if __package__:
        from .device_memory import check_active_budget
    else:
        from device_memory import check_active_budget
    check_active_budget()


def capped_simplify(mesh,target,*,cost_start=1e-9,cost_max=1e-8,max_steps=256,edge_penalty=.05,skinny_penalty=.005,guard=native_guard,on_progress=None):
    """Use the verified native step API, not simplify()'s unlimited escalation."""
    if target<=0 or not 0<cost_start<=cost_max or max_steps<1:
        raise ValueError("Invalid capped simplification parameters")
    n=int(mesh.num_faces)
    original=n
    history=[]
    thresh=cost_start
    stagnant=0
    for step in range(max_steps):
        if n<=target:
            break
        guard()
        _,new=mesh.cu_mesh.simplify_step(edge_penalty,skinny_penalty,thresh,False)
        guard()
        new=int(new)
        if not 0<new<=n:
            raise GeometryQualityError("Native simplifier returned invalid face count")
        history.append({"step":step+1,"threshold":thresh,"before":n,"after":new})
        ratio=(n-new)/n
        stagnant=stagnant+1 if ratio<.001 else 0
        n=new
        if on_progress is not None:
            on_progress(step+1,n,original)
        if n<=target:
            break
        if ratio<.01 and thresh<cost_max:
            thresh=min(cost_max,thresh*2)
            stagnant=0
        if stagnant>=3:
            break
    return {"original_faces":original,"target_faces":target,"actual_faces":n,
            "target_reached":n<=target,"max_cost":cost_max,"history":history}


def simplify_candidate(mesh,target,stage):
    if stage=="final":
        if __package__:
            from .direct_remesh import direct_enabled
        else:
            from direct_remesh import direct_enabled
        if direct_enabled():
            return rollback_final_simplify(mesh,target)
    if __package__:
        from .geometry_audit import record
    else:
        from geometry_audit import record
    checkpoints=[.75,.5,.25]
    def progress(step,n,original):
        if stage!="final" or not checkpoints or n>original*checkpoints[0]:
            return
        while checkpoints and n<=original*checkpoints[0]:
            checkpoints.pop(0)
        if __package__:
            from .geometry_audit import validate_progress
        else:
            from geometry_audit import validate_progress
        v,f=mesh.read()
        validate_progress("F_progress_"+str(step),v,f)
        del v,f
    report=capped_simplify(mesh,target,on_progress=progress,
        cost_start=setting("SPATIALA_GEOMETRY_COST_START",1e-9,float,1e-12,1e-5),
        cost_max=(setting("SPATIALA_GEOMETRY_FINAL_COST_MAX",1e-6,float,1e-12,1e-5)
                  if stage=="final" else setting("SPATIALA_GEOMETRY_COST_MAX",1e-8,float,1e-12,1e-5)),
        max_steps=setting("SPATIALA_GEOMETRY_MAX_STEPS",256,int,1,1024),
        edge_penalty=setting("SPATIALA_GEOMETRY_EDGE_PENALTY",.05,float,0,1),
        skinny_penalty=setting("SPATIALA_GEOMETRY_SKINNY_PENALTY",.005,float,0,1))
    record("simplification_"+stage,report)
    LOG.info("Quality simplification %s: %d -> %d faces, target=%d, max_cost=%g",
             stage,report["original_faces"],report["actual_faces"],target,report["max_cost"])
    if not report["target_reached"]:
        # Save the failed mesh's depth signature without reporting completion.
        if __package__:
            from .geometry_audit import capture
        else:
            from geometry_audit import capture
        v,f=mesh.read()
        capture("C_cost_cap_candidate" if stage=="initial" else "F_cost_cap_candidate",v,f)
        del v,f
        raise GeometryQualityError(f"{stage}: cost cap reached at {report['actual_faces']} faces; target={target}; not increasing cost")
    return report


def prepare_initial(mesh):
    import cumesh
    import torch
    if __package__:
        from .geometry_audit import active,record
    else:
        from geometry_audit import active,record
    if not active():
        raise RuntimeError("Quality preservation requires SPATIALA_GEOMETRY_AUDIT=1 or GATE=1")
    torch.cuda.empty_cache()
    native=cumesh.CuMesh()
    native.init(mesh.vertices,mesh.faces)
    native_guard()
    # Do not split tens of millions of raw non-manifold edges into duplicate
    # vertices or delete arbitrary incident faces. Clean redundancies first.
    before=int(native.num_faces)
    native.remove_duplicate_faces()
    native_guard()
    native.remove_degenerate_faces()
    native_guard()
    record("initial_cleanup",{"faces_before":before,"faces_after":int(native.num_faces),
                              "method":"CuMesh duplicate/degenerate removal; no component deletion"})
    mode=os.getenv("SPATIALA_GEOMETRY_INITIAL_MODE","direct")
    if mode=="guarded":
        simplify_candidate(native,initial_target(),"initial")
    elif mode not in ("raw","direct"):
        raise ValueError("SPATIALA_GEOMETRY_INITIAL_MODE must be guarded, raw or direct")
    else:
        record("simplification_initial",{"mode":mode,"target_reached":None,
               "actual_faces":int(native.num_faces),"no_edge_collapses":True})
    mesh.vertices,mesh.faces=native.read()
    del native
    torch.cuda.empty_cache()
    native_guard()


def final_cleanup(mesh):
    import torch
    if __package__:
        from .geometry_audit import host_guard,record
    else:
        from geometry_audit import host_guard,record
    v,f=mesh.read()
    host_guard(len(v)*64+len(f)*192)
    vv,ff,report=exact_cleanup(v.detach().cpu().numpy(),f.detach().cpu().numpy())
    device=v.device
    del v,f
    mesh.init(torch.from_numpy(vv).to(device=device,dtype=torch.float32),
              torch.from_numpy(ff).to(device=device,dtype=torch.int32))
    native_guard()
    # Split non-manifold incidence for UV preparation, without deleting faces.
    # Exact-position-welded final audit will still reject geometric intersections.
    mesh.repair_non_manifold_edges()
    native_guard()
    mesh.unify_face_orientations()
    native_guard()
    report["after_native_repair_faces"]=int(mesh.num_faces)
    record("final_cleanup",report)


def validate_native_geometry():
    """Cheap installed-wheel canary, before expensive model inference."""
    import cumesh
    import torch
    import trimesh
    sample=trimesh.creation.icosphere(subdivisions=2,radius=.25)
    v=torch.as_tensor(np.asarray(sample.vertices),dtype=torch.float32,device="cuda")
    f=torch.as_tensor(np.asarray(sample.faces),dtype=torch.int32,device="cuda")
    native=cumesh.CuMesh()
    native.init(v,torch.cat((f,f[:1],f[:1,:1].expand(1,3)),dim=0).contiguous())
    native.remove_duplicate_faces()
    native.remove_degenerate_faces()
    if int(native.num_faces)!=len(f):
        raise RuntimeError("CuMesh cleanup canary failed")
    report=capped_simplify(native,len(f)-1,cost_start=1e-8,cost_max=1e-8,max_steps=1)
    if not report["history"]:
        raise RuntimeError("CuMesh capped native step was not exercised")
    native.repair_non_manifold_edges()
    native.unify_face_orientations()
    vv,ff=native.read()
    if not len(ff) or not bool(torch.isfinite(vv).all().item()):
        raise RuntimeError("CuMesh geometry canary produced invalid mesh")
    torch.cuda.synchronize()
    native_guard()
    LOG.info("CuMesh quality-path native API canary PASSED")
    if __package__:
        from .direct_remesh import direct_enabled, validate_native_remesh
    else:
        from direct_remesh import direct_enabled, validate_native_remesh
    if direct_enabled():
        del native,v,f,vv,ff
        torch.cuda.empty_cache()
        validate_native_remesh()


def rollback_schedule(mesh,target,*,snapshot,restore,evaluate,persist,
                      cost_start,cost_max,max_steps,max_rollbacks,
                      edge_penalty,skinny_penalty,guard=native_guard,
                      batch_fraction=.10,batch_steps=12,
                      step_yield_fraction=.01,step_yield_patience=0):
    """Transactional native collapse batches with a CPU last-good checkpoint.

    Rejected geometry is never the starting point of another batch.
    Keep the accepted geometry, cumulative reference and original face target.
    No implicit face-target increase, tolerance increase or cap escalation.
    """
    if not 0<cost_start<=cost_max or target<1 or max_steps<1 or max_rollbacks<0 or not 0<batch_fraction<1 or batch_steps<1:
        raise ValueError("Invalid rollback simplification schedule")
    if not 0<step_yield_fraction<=.1 or not 0<=step_yield_patience<=batch_steps:
        raise ValueError("Invalid per-step yield policy")
    import time
    original=accepted=int(mesh.num_faces)
    saved=snapshot(mesh)
    cost=cost_start
    ceiling=cost_max
    batch_limit=batch_steps
    rejected=None
    probing=False
    stop_reason="step_limit"
    steps=rollbacks=batches=0
    history=[]
    while accepted>target and steps<max_steps:
        batches+=1
        n=accepted
        low_yield_steps=0
        batch_end="batch_step_limit"
        for _ in range(min(batch_limit,max_steps-steps)):
            step_started=time.monotonic()
            guard()
            _,new=mesh.cu_mesh.simplify_step(edge_penalty,skinny_penalty,cost,False)
            guard()
            new=int(new)
            if not 0<new<=n:
                raise GeometryQualityError("Native simplifier returned invalid face count")
            steps+=1
            reduction=(n-new)/n
            history.append({"step":steps,"batch":batches,"threshold":cost,"before":n,"after":new,
                            "reduction_fraction":reduction,"seconds":time.monotonic()-step_started})
            low_yield_steps=low_yield_steps+1 if reduction<step_yield_fraction else 0
            n=new
            if n<=target:
                batch_end="target_reached"
                break
            if n<=accepted*(1-batch_fraction):
                batch_end="face_reduction_checkpoint"
                break
            if reduction==0:
                batch_end="no_step_progress"
                break
            if (step_yield_patience and low_yield_steps>=step_yield_patience
                    and not probing and (cost<ceiling or rejected is not None)):
                # Evaluate the low-yield geometry before changing any cost.
                # This avoids spending whole batches at an exhausted threshold.
                batch_end="low_step_yield"
                break
        audit_started=time.monotonic()
        result=evaluate(mesh,batches,steps)
        audit_seconds=time.monotonic()-audit_started
        if result["pass"]:
            old=accepted
            accepted=n
            # Avoid keeping two CPU snapshots at once.
            saved=None
            if accepted>target:
                saved=snapshot(mesh)
            history.append({"batch":batches,"decision":"accepted","faces":accepted,
                            "threshold":cost,"surface":result,"batch_end":batch_end,
                            "audit_seconds":audit_seconds})
            persist({"original_faces":original,"target_faces":target,"actual_faces":accepted,
                     "steps":steps,"rollbacks":rollbacks,"history":history,"target_reached":accepted<=target})
            if accepted<=target:
                stop_reason="target_reached"
                break
            if probing:
                probing=False
                # A single-step probe at a formerly rejected cost is only
                # accepted after rechecking both cumulative references.
                if accepted<old:
                    rejected=None
                    ceiling=cost_max
                    batch_limit=min(batch_steps,2)
                else:
                    stop_reason="probe_no_progress"
                    break
            elif batch_limit<batch_steps and accepted<old:
                batch_limit=min(batch_steps,batch_limit*2)
            if (old-accepted)/old<.01 or batch_end=="low_step_yield":
                if cost>=ceiling:
                    if rejected is not None and accepted<rejected["faces"] and rollbacks<=max_rollbacks:
                        cost=rejected["cost"]
                        ceiling=cost
                        batch_limit=1
                        probing=True
                        history.append({"decision":"probe","faces":accepted,
                                        "threshold":cost,"batch_steps":1})
                    else:
                        # A low but positive reduction is not stagnation.
                        # Stay inside the cost/step budget and continue.
                        if accepted==old:
                            stop_reason="cost_ceiling_no_progress"
                            break
                else:
                    cost=min(ceiling,cost*2)
        else:
            rollbacks+=1
            history.append({"batch":batches,"decision":"rollback","rejected_faces":n,
                            "restored_faces":accepted,"threshold":cost,"surface":result,
                            "batch_end":batch_end,"audit_seconds":audit_seconds})
            restore(mesh,saved)
            guard()
            persist({"original_faces":original,"target_faces":target,"actual_faces":accepted,
                     "steps":steps,"rollbacks":rollbacks,"history":history,"target_reached":False})
            # Retry a lower cost and a shorter batch first. A former cost may
            # only be reprobed after accepted geometry changes, one step at a
            # time; all trials remain inside the original absolute cost cap.
            rejected={"cost":cost,"faces":accepted}
            probing=False
            ceiling=min(cost_max,cost/2)
            cost=cost/4
            batch_limit=max(1,batch_limit//2)
            if rollbacks>max_rollbacks or cost<1e-12:
                stop_reason="rollback_limit" if rollbacks>max_rollbacks else "minimum_cost"
                break
    if accepted<=target:
        stop_reason="target_reached"
    return {"original_faces":original,"target_faces":target,"actual_faces":accepted,
            "steps":steps,"rollbacks":rollbacks,"history":history,"target_reached":accepted<=target,
            "stop_reason":stop_reason}


def rollback_final_simplify(mesh,target):
    import torch
    if __package__:
        from .geometry_audit import host_guard,record,progress_result,capture
        from .device_memory import require_workspace,mark_profile_stage
    else:
        from geometry_audit import host_guard,record,progress_result,capture
        from device_memory import require_workspace,mark_profile_stage
    def snapshot(native):
        v,f=native.read()
        host_guard(v.numel()*v.element_size()+f.numel()*f.element_size())
        return v.detach().to("cpu",copy=True),f.detach().to("cpu",copy=True)
    def restore(native,saved):
        if saved is None:
            raise RuntimeError("Missing accepted geometry snapshot")
        v,f=saved
        require_workspace(2*(v.numel()*v.element_size()+f.numel()*f.element_size()),
                          "final simplification rollback")
        native.init(v.cuda(),f.cuda())
        if int(native.num_faces)!=len(f):
            raise RuntimeError("Rollback failed to restore face count")
        rv,rf=native.read()
        if not torch.equal(rv.cpu(),v) or not torch.equal(rf.cpu(),f):
            raise RuntimeError("Rollback failed to restore exact geometry")
        del rv,rf
        torch.cuda.empty_cache()
    def evaluate(native,batch,steps):
        mark_profile_stage("geometry.final_batch_"+str(batch))
        v,f=native.read()
        result=progress_result(f"F_progress_{batch}_{steps}",v,f)
        del v,f
        return result
    def persist(report):
        record("simplification_final",report)
    batch_steps=setting("SPATIALA_FINAL_BATCH_STEPS",12,int,1,32)
    report=rollback_schedule(mesh,target,snapshot=snapshot,restore=restore,
        evaluate=evaluate,persist=persist,
        cost_start=setting("SPATIALA_GEOMETRY_COST_START",1e-9,float,1e-12,1e-5),
        cost_max=setting("SPATIALA_GEOMETRY_FINAL_COST_MAX",1e-6,float,1e-12,1e-5),
        max_steps=setting("SPATIALA_GEOMETRY_MAX_STEPS",256,int,1,1024),
        max_rollbacks=setting("SPATIALA_FINAL_MAX_ROLLBACKS",3,int,0,8),
        batch_fraction=setting("SPATIALA_FINAL_BATCH_FRACTION",.10,float,.02,.25),
        batch_steps=batch_steps,
        step_yield_fraction=setting("SPATIALA_FINAL_STEP_YIELD_FRACTION",.01,float,.001,.1),
        step_yield_patience=setting("SPATIALA_FINAL_STEP_YIELD_PATIENCE",min(2,batch_steps),int,0,batch_steps),
        edge_penalty=setting("SPATIALA_GEOMETRY_EDGE_PENALTY",.05,float,0,1),
        skinny_penalty=setting("SPATIALA_GEOMETRY_SKINNY_PENALTY",.005,float,0,1))
    persist(report)
    if not report["target_reached"]:
        v,f=mesh.read()
        capture("F_best_accepted",v,f)
        del v,f
        raise GeometryQualityError(f"Final simplification stopped at last accepted {report['actual_faces']} faces; requested target {target}; quality bounds unchanged")
    return report
