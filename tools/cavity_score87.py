"""CPU-only independent benchmark scoring. Ground truth NEVER enters inference.
Proper similarity candidates from a convex-hull exterior; conservative abstention.
"""
from __future__ import annotations
import argparse
import ctypes as C
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull

TOL=.02
MIN_IOU=.95
MIN_COVERAGE=.98
MIN_CAVITY_FRACTION=.90
VIEWS=('source','heldout1','heldout2')


def alignment_candidates(vertices,reference_vertices):
    """PCA orientations + all proper axis permutations; fit on convex hull only.
    No per-cavity fitting or anisotropic scale. Candidate search is approximate.
    """
    v=np.asarray(vertices[::max(1,len(vertices)//100000)],dtype=np.float64)
    # Include extreme vertices from each axis, avoiding an exhaustive copy.
    v=np.vstack([v,*[vertices[[int(np.argmin(vertices[:,a])),int(np.argmax(vertices[:,a]))]] for a in range(3)]])
    hull=v[ConvexHull(v).vertices];hull=hull[np.unique(hull,axis=0,return_index=True)[1]]
    center=hull.mean(0);_,U=np.linalg.eigh(np.cov((hull-center).T));U=U[:,::-1]
    if np.linalg.det(U)<0:U[:,-1]*=-1
    rv=np.asarray(reference_vertices,dtype=float);rh=rv[ConvexHull(rv).vertices];_,V=np.linalg.eigh(np.cov((rh-rh.mean(0)).T));V=V[:,::-1]
    if np.linalg.det(V)<0:V[:,-1]*=-1
    target=np.array([rv.min(0),rv.max(0)]);extent=target[1]-target[0];tc=target.mean(0)
    out=[]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1,1),repeat=3):
            R=(U[:,perm]*np.asarray(signs)[None,:])@V.T
            if np.linalg.det(R)<0:continue
            q=hull@R;lo=q.min(0);hi=q.max(0);e=hi-lo
            if np.min(e)<=0:continue
            scale=float(e@extent/(e@e));translation=tc-scale*(lo+hi)/2
            err=float(np.max(np.abs(scale*e-extent)))
            out.append(dict(rotation=R.tolist(),scale=scale,translation=translation.tolist(),extent_error=err))
    return sorted(out,key=lambda a:a['extent_error'])


def render(vertices,faces,pose,cam,raster):
    """Perspective-correct first-hit depth using original triangle rasterizer."""
    R=np.array(pose['rotation']);scale=pose['scale'];t=np.array(pose['translation'])
    require=np.linalg.det(R)>0 and np.allclose(R.T@R,np.eye(3),atol=1e-8) and scale>0
    if not require:raise ValueError('Not a proper similarity')
    S=768;eye=np.array(cam['eye']);cr=np.array(cam['rotation']);focal=cam['focal'];principal=np.array(cam['principal'])
    projected=np.empty((len(vertices),3),np.float32)
    for start in range(0,len(vertices),262144):
        q=(scale*np.asarray(vertices[start:start+262144],dtype=np.float64)@R+t-eye)@cr.T
        if np.any(q[:,2]<=.11):raise ValueError('Invalid camera projection')
        projected[start:start+len(q)]=np.c_[q[:,:2]/q[:,2:3]*focal+principal,10-1/q[:,2]]
    lib=C.CDLL(str(raster));fn=lib.raster_layers;fn.argtypes=[C.c_void_p,C.c_int64,C.c_void_p,C.c_int64,C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_double,C.c_double,C.c_void_p,C.c_void_p,C.c_int64,C.c_void_p,C.c_int64,C.c_void_p];fn.restype=C.c_int
    d=np.full((S,S),np.inf,np.float32);matrix=np.ascontiguousarray(np.column_stack([np.eye(3),np.zeros(3)]),np.float64)
    for start in range(0,len(faces),262144):
        f=np.ascontiguousarray(faces[start:start+262144],np.int64)
        status=fn(projected.ctypes.data,len(projected),f.ctypes.data,len(f),matrix.ctypes.data,d.ctypes.data,S,S,0,10,None,None,0,None,0,None)
        if status:raise ValueError('Rasterizer rejected mesh')
    mask=np.isfinite(d);d[mask]=1/(10-d[mask]);return d


def score(pred,open_ref,closed_ref,truth):
    a,b=np.isfinite(open_ref),np.isfinite(closed_ref)
    if not np.array_equal(a,b):raise ValueError('Reference silhouette mismatch')
    roi=np.zeros(a.shape,bool);roi[a]=(open_ref[a]-closed_ref[a])>.015
    if not roi.any():raise ValueError('Empty reference recess')
    ext=a&~roi;hit=np.isfinite(pred);common=ext&hit;target=open_ref if truth=='recess' else closed_ref
    delta=np.full(a.shape,np.inf);delta[hit&a]=np.abs(pred[hit&a]-target[hit&a]);err=delta[common]
    iou=float((a&hit).sum()/(a|hit).sum());coverage=float(common.sum()/ext.sum());p95=float(np.percentile(err,95)) if len(err) else None
    opening=np.zeros(a.shape,bool);opening[hit&a]=pred[hit&a]-closed_ref[hit&a]>.015
    out=dict(iou=iou,exterior_coverage=coverage,exterior_p95=p95,roi_pixels=int(roi.sum()),
        roi_hit_fraction=float((roi&hit).sum()/roi.sum()),target_depth_match_fraction=float((roi&(delta<=TOL)).sum()/roi.sum()),
        opening_fraction=float((roi&opening).sum()/roi.sum()),unexpected_exterior_opening_fraction=float((ext&opening).sum()/ext.sum()),
        no_hit_fraction=float((roi&~hit).sum()/roi.sum()),
        cavity_depth_median=float(np.median(pred[roi&hit]-closed_ref[roi&hit])) if (roi&hit).any() else None)
    out['exterior_gate']=bool(iou>=MIN_IOU and coverage>=MIN_COVERAGE and p95 is not None and p95<=TOL)
    out['cavity_gate']=bool(out['target_depth_match_fraction']>=MIN_CAVITY_FRACTION and out['no_hit_fraction']<=.02 and out['unexpected_exterior_opening_fraction']<=.02 and (out['opening_fraction']>=MIN_CAVITY_FRACTION if truth=='recess' else out['opening_fraction']<=.02))
    return out


def evaluate(vertices,faces,benchmark,case,raster):
    import trimesh
    b=Path(benchmark);family,truth=case.split('_');report=json.loads((b/'report.json').read_text());spec=next(x for x in report['cases'] if x['name']==case)
    ref=trimesh.load(b/(family+'_closed.ply'),process=False);poses=alignment_candidates(vertices,ref.vertices)
    # Retain ALL extent-compatible rotations, including symmetries; no cavity-dependent ranking.
    plausible=[p for p in poses if p['extent_error']<=TOL]
    with np.load(b/(family+'_recess-depth.npz'),allow_pickle=False) as a,np.load(b/(family+'_closed-depth.npz'),allow_pickle=False) as c:
        results=[]
        for p in plausible:
            row=dict(pose=p,views={})
            for cam in spec['cameras']:
                name=cam['view'];d=render(vertices,faces,p,cam,raster);row['views'][name]=score(d,a[name],c[name],truth)
            row['exterior_gate']=all(v['exterior_gate'] for v in row['views'].values())
            row['cavity_gate']=all(v['cavity_gate'] for v in row['views'].values());results.append(row)
    accepted=[r for r in results if r['exterior_gate']];decisions={r['cavity_gate'] for r in accepted}
    # No success claim if proper rotations disagree. Approximate pose search can miss poses;
    # an accepted result is a diagnostic only, never production authorization.
    outcome='abstain_alignment' if not accepted else 'abstain_ambiguous' if len(decisions)>1 else 'pass' if decisions=={True} else 'fail'
    return dict(case=case,outcome=outcome,pose_candidates=len(poses),extent_compatible=len(plausible),exterior_accepted=len(accepted),results=results,
        tolerance=TOL,limitations=['PCA/hull initializers are approximate; real decoder geometry may require further independently validated pose search.', 'Reference labels and paired depths are evaluation-only.', 'No cavity edits or production acceptance.'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--case',choices=['box_recess','box_closed'],required=True);p.add_argument('--mesh',type=Path,required=True);p.add_argument('--raster',type=Path,required=True);p.add_argument('--report',type=Path,required=True);args=p.parse_args()
    if not (args.mesh/'VERIFIED').exists():raise ValueError('Unverified mesh capture')
    v=np.load(args.mesh/'baseline-vertices.npy',mmap_mode='r',allow_pickle=False);f=np.load(args.mesh/'baseline-faces.npy',mmap_mode='r',allow_pickle=False)
    result=evaluate(v,f,args.benchmark,args.case,args.raster);args.report.write_text(json.dumps(result,indent=2,allow_nan=False));print(result['outcome'])
