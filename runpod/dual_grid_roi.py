"""Diagnostic-only CPU replay of the upstream inference dual-grid converter.

No CUDA operations other than copying existing tensors to CPU. The converter
itself remains unchanged. This implements its coordinate lookup, all-four
neighbor rule, and weighted diagonal selection, not a new production converter.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import tempfile
import numpy as np

if __package__:
    from .geometry_depth import CAMERA, WIDTH, HEIGHT, DepthRaster, projection, save_depth
else:
    from geometry_depth import CAMERA, WIDTH, HEIGHT, DepthRaster, projection, save_depth

OFFSETS = np.array([[[0,0,0],[0,0,1],[0,1,1],[0,1,0]],
                    [[0,0,0],[1,0,0],[1,0,1],[0,0,1]],
                    [[0,0,0],[0,1,0],[1,1,0],[1,0,0]]], dtype=np.int32)
SPLIT1 = np.array([0,1,2,0,2,3])
SPLIT2 = np.array([0,1,3,3,1,2])
BATCH = 262144
MAX_ROWS = 1500000
MAX_FACES = 4000000
MAX_ARCHIVE = 128 * 1024**2
HALO_PIXELS = 32


def host(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def rectangle():
    x,y = CAMERA["roi_center"]
    rx,ry = CAMERA["roi_radii"]
    return np.array([x-rx,y-ry,x+rx,y+ry], dtype=np.float64)


def inside(xy, rect, pad=0):
    return ((xy[:,0] >= rect[0]-pad) & (xy[:,0] <= rect[2]+pad) &
            (xy[:,1] >= rect[1]-pad) & (xy[:,1] <= rect[3]+pad))


def projected(v, matrix):
    return v @ matrix[:2,:3].T + matrix[:2,3]


def capture(directory, fn, args, kwargs, result):
    """Capture matched input fields and actual triangles after the real call."""
    bound = inspect.signature(fn).bind(*args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    if a["train"] or a["split_weight"] is None or a["voxel_size"] is not None:
        raise ValueError("ROI trace supports the observed weighted grid_size inference path only")
    grid = host(a["grid_size"])
    if grid.ndim == 0:
        grid = np.repeat(grid,3)
    grid = np.asarray(grid,dtype=np.int64)
    box = np.asarray(host(a["aabb"]),dtype=np.float32)
    if grid.shape != (3,) or np.any(grid <= 1) or box.shape != (2,3):
        raise ValueError("Unexpected grid or AABB")
    voxel = (box[1]-box[0])/grid.astype(np.float32)
    if not np.all(np.isfinite(voxel)) or np.any(voxel <= 0):
        raise ValueError("Invalid voxel size")
    matrix = projection("upstream")
    rect = rectangle()
    # A neighbor quad spans at most 3 voxel widths per axis, including
    # the observed decoder's [-0.5,1.5] dual vertex range.
    # Require conservative screen margin for every possible quad vertex.
    bound_px = 3 * (np.abs(matrix[:2,:3]) @ voxel.astype(np.float64))
    if np.max(bound_px) * 2 + 2 >= HALO_PIXELS:
        raise ValueError("Grid too coarse for configured diagnostic halo")
    coords,dual,flags,weights = (a[k] for k in ("coords","dual_vertices","intersected_flag","split_weight"))
    verts,faces = result
    n = len(coords)
    if n > 100000000 or len(verts)!=n or tuple(coords.shape)!=(n,3) or tuple(dual.shape)!=(n,3) or tuple(flags.shape)!=(n,3) or tuple(weights.shape)!=(n,1) or len(faces)%2:
        raise ValueError("Unexpected converter input or vertex/index relationship")
    parts = {k: [] for k in ("row_ids","coords","dual_vertices","intersected_flag","split_weight","gpu_vertices")}
    rows = 0
    for start in range(0,n,BATCH):
        end = min(start+BATCH,n)
        c,d = host(coords[start:end]),host(dual[start:end])
        if c.dtype!=np.int32 or d.dtype!=np.float32:
            raise ValueError("Unexpected coordinate/dual dtype")
        if np.any(c<0) or np.any(c>=grid) or not np.isfinite(d).all() or np.any(d<-.5) or np.any(d>1.5):
            raise ValueError("Coordinates/dual values violate supported halo assumptions")
        anchor = c.astype(np.float32)*voxel + box[0]
        keep = inside(projected(anchor,matrix),rect,HALO_PIXELS)
        if not keep.any():
            continue
        ids = np.flatnonzero(keep)
        rows += len(ids)
        if rows > MAX_ROWS:
            raise ValueError("ROI exceeds host/disk row cap; no truncated replay")
        f,w = host(flags[start:end]),host(weights[start:end])
        v = host(verts[start:end])
        if f.dtype!=np.bool_ or w.dtype!=np.float32 or v.dtype!=np.float32:
            raise ValueError("Unexpected flag/weight/output dtype")
        for key,value in (("row_ids",(ids+start).astype(np.int32)),("coords",c[keep]),("dual_vertices",d[keep]),("intersected_flag",f[keep]),("split_weight",w[keep]),("gpu_vertices",v[keep])):
            parts[key].append(value)
    if not rows:
        raise ValueError("No active voxels in diagnostic ROI")
    data = {k:np.concatenate(v,axis=0) for k,v in parts.items()}
    # A CPU dense index table avoids searching the entire face list for each
    # selected voxel. Bounded by n <= 100M (400 MB); never copied to GPU.
    lookup = np.full(n,-1,dtype=np.int32)
    lookup[data["row_ids"]] = np.arange(rows,dtype=np.int32)
    fp, fi = [], []
    total = 0
    for start in range(0,len(faces),BATCH):
        f = host(faces[start:start+BATCH])
        if not np.issubdtype(f.dtype,np.integer) or np.any(f<0) or np.any(f>=n):
            raise ValueError("Invalid native output indices")
        local = lookup[f]
        keep = (local>=0).all(axis=1)
        total += int(keep.sum())
        if total > MAX_FACES:
            raise ValueError("ROI exceeds face cap; no truncated replay")
        if keep.any():
            fp.append(local[keep])
            fi.append((np.flatnonzero(keep)+start).astype(np.int64))
    data["gpu_faces"] = np.concatenate(fp) if fp else np.empty((0,3),np.int32)
    data["gpu_face_ids"] = np.concatenate(fi) if fi else np.empty(0,np.int64)
    data.update(grid_size=grid,aabb=box,voxel_size=voxel,projection=matrix,
                rectangle=rect,halo_pixels=np.array(HALO_PIXELS),quad_bound_pixels=bound_px,
                source_rows=np.array(n),source_faces=np.array(len(faces)))
    directory = Path(directory)/"dual-grid-roi"
    directory.mkdir(parents=True,exist_ok=True)
    target=directory/"converter-input-output.npz"
    temp=directory/".capture.tmp"
    try:
        with temp.open("wb") as stream:
            np.savez_compressed(stream,**data)
        if temp.stat().st_size>MAX_ARCHIVE:
            raise ValueError("ROI exceeds archive cap")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    metadata=dict(rows=rows,faces=total,bytes=target.stat().st_size,
                  grid_size=grid.tolist(),halo_pixels=HALO_PIXELS,
                  source_rows=n,source_faces=len(faces),
                  source_revision=__import__("os").getenv("SPATIALA_REVISION","unknown"))
    (directory/"capture.json").write_text(json.dumps(metadata,indent=2))
    return metadata


def keys(c,grid):
    c=np.asarray(c,dtype=np.int64)
    return (c[...,0]*grid[1]+c[...,1])*grid[2]+c[...,2]


def reconstruct(data):
    """Exact-coordinate lookup replacing the CUDA hash table on CPU only."""
    c,d,flags,w=(data[k] for k in ("coords","dual_vertices","intersected_flag","split_weight"))
    grid=data["grid_size"]
    kk=keys(c,grid)
    order=np.argsort(kk)
    sorted_keys=kk[order]
    if np.any(sorted_keys[1:]==sorted_keys[:-1]):
        raise ValueError("Duplicate voxel coordinates: CPU replay ambiguous")
    vertices=(c.astype(np.float32)+d)*data["voxel_size"]+data["aabb"][0]
    anchor,axis=np.nonzero(flags)
    query=c[anchor,None,:]+OFFSETS[axis]
    qk=keys(query,grid)
    pos=np.searchsorted(sorted_keys,qk)
    safe=np.minimum(pos,len(kk)-1)
    valid_coord=((query>=0)&(query<grid)).all(axis=2)
    found=valid_coord & (pos<len(kk)) & (sorted_keys[safe]==qk)
    neighbors=np.where(found,order[safe],-1).astype(np.int32)
    complete=found.all(axis=1)
    # Candidates safely away from crop boundary. Missing neighbors here
    # represent absence in the full coordinate field, not omitted ROI rows.
    anchor_xy=projected(c[anchor].astype(np.float32)*data["voxel_size"]+data["aabb"][0],data["projection"])
    interior=inside(anchor_xy,data["rectangle"],float(data["halo_pixels"])/2)
    # Native hash key behavior at the global volume boundary isn't assumed.
    # Report such candidates; comparison is inconclusive if they can affect ROI.
    boundary=interior & ~valid_coord.all(axis=1)
    if boundary.any():
        raise ValueError("Global grid-boundary candidates in core; cannot assume hash parity")
    quads=neighbors[complete]
    weight=w[quads,0]
    first=(weight[:,0]*weight[:,2])>(weight[:,1]*weight[:,3])
    faces=np.where(first[:,None],quads[:,SPLIT1],quads[:,SPLIT2]).reshape(-1,3)
    candidates=dict(anchor_local=anchor[interior],axis=axis[interior],
                    neighbor_local=neighbors[interior],complete=complete[interior])
    return vertices,faces,candidates


def core_faces(vertices,faces,data):
    xy=projected(vertices,data["projection"])
    p=xy[faces]
    lo=p.min(axis=1); hi=p.max(axis=1)
    r=data["rectangle"]
    return faces[(hi[:,0]>=r[0])&(lo[:,0]<=r[2])&(hi[:,1]>=r[1])&(lo[:,1]<=r[3])]


def canonical(faces):
    # Compare oriented triangle multisets, invariant to cyclic rotation and
    # global face order, retaining duplicates and reversed winding differences.
    pivot=np.argmin(faces,axis=1)
    out=np.take_along_axis(faces,(pivot[:,None]+np.arange(3))%3,axis=1)
    return out[np.lexsort((out[:,2],out[:,1],out[:,0]))]


def compare_depth(a,b,mask,tol=2e-6):
    hits_a=np.isfinite(a); hits_b=np.isfinite(b)
    common=mask&hits_a&hits_b
    delta=np.abs(a[common]-b[common])
    return dict(hit_mismatch=int((mask&(hits_a!=hits_b)).sum()),
                max_abs=float(delta.max()) if len(delta) else None,
                pixels_over_tolerance=int((delta>tol).sum()),
                common_hits=int(common.sum()),tolerance=tol)


def replay(capture_path, raw_depth_path, output, raster=None):
    """CPU comparison; requires full raw stage map to validate the crop."""
    with np.load(capture_path,allow_pickle=False) as archive:
        data={k:archive[k] for k in archive.files}
    with np.load(raw_depth_path,allow_pickle=False) as archive:
        raw,mask=archive["depth"],archive["roi"]
    if raw.shape!=(HEIGHT,WIDTH) or mask.shape!=raw.shape or not mask.any():
        raise ValueError("Invalid raw stage reference")
    if not np.array_equal(data["projection"],projection("upstream")) or not np.array_equal(data["rectangle"],rectangle()):
        raise ValueError("Camera mismatch")
    v,f,candidates=reconstruct(data)
    gv,gf=data["gpu_vertices"],data["gpu_faces"]
    raster=raster or DepthRaster()
    gpu_depth=raster.depth(gv,gf,data["projection"])
    cpu_depth=raster.depth(v,f,data["projection"])
    crop_check=compare_depth(raw,gpu_depth,mask)
    cpu_check=compare_depth(gpu_depth,cpu_depth,mask)
    gf_core=canonical(core_faces(gv,gf,data))
    cf_core=canonical(core_faces(v,f,data))
    vertex_delta=float(np.max(np.abs(v-gv)))
    same_faces=bool(np.array_equal(gf_core,cf_core))
    crop_ok=(crop_check["hit_mismatch"]==0 and crop_check["pixels_over_tolerance"]==0 and crop_check["common_hits"]>0)
    out=dict(crop_validated=crop_ok,crop_vs_full_raw=crop_check,cpu_vs_gpu=cpu_check,
             cpu_core_triangles=len(cf_core),gpu_core_triangles=len(gf_core),
             oriented_triangle_multisets_match=same_faces,max_vertex_delta=vertex_delta,
             candidate_count=len(candidates["complete"]),
             missing_neighbor_candidates=int((~candidates["complete"]).sum()),
             gpu_deep_pixels=int((mask&(gpu_depth>3.7)&np.isfinite(gpu_depth)).sum()),
             cpu_deep_pixels=int((mask&(cpu_depth>3.7)&np.isfinite(cpu_depth)).sum()))
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    save_depth(output,"gpu_roi",gpu_depth,{"source":"actual GPU converter output"})
    save_depth(output,"cpu_replay",cpu_depth,{"source":"independent upstream rule replay"})
    np.savez_compressed(output/"quad_candidates.npz",**candidates)
    # Diagnostic OBJ only; not a repaired or production mesh.
    for name,vertices,faces in (("gpu_roi",gv,gf),("cpu_replay",v,f)):
        with (output/(name+".obj")).open("w") as stream:
            for start in range(0,len(vertices),BATCH):
                np.savetxt(stream,vertices[start:start+BATCH],fmt="v %.9g %.9g %.9g")
            for start in range(0,len(faces),BATCH):
                np.savetxt(stream,faces[start:start+BATCH]+1,fmt="f %d %d %d")
    (output/"comparison.json").write_text(json.dumps(out,indent=2))
    return out


def smoke_test():
    # Build a single known x-axis quad in the real diagnostic ROI.
    grid=np.array([1408]*3)
    box=np.array([[-.5]*3,[.5]*3],np.float32)
    voxel=(box[1]-box[0])/grid.astype(np.float32)
    m=projection("upstream")
    xy=np.array(CAMERA["roi_center"])
    world=np.linalg.lstsq(m[:,:3],np.array([*xy,3.4])-m[:,3],rcond=None)[0]
    origin=np.rint((world-box[0])/voxel).astype(np.int32)
    c=origin+OFFSETS[0]
    d=np.full((4,3),.5,np.float32)
    flags=np.zeros((4,3),bool); flags[0,0]=True
    w=np.array([[2],[1],[2],[1]],np.float32)
    v=(c.astype(np.float32)+d)*voxel+box[0]
    f=np.array([[0,1,2],[0,2,3]],np.int32)
    def converter(coords,dual_vertices,intersected_flag,split_weight,aabb,voxel_size=None,grid_size=None,train=False):
        return v,f
    with tempfile.TemporaryDirectory() as root:
        capture(root,converter,(c,d,flags,w),dict(aabb=box,grid_size=grid),(v,f))
        raw=DepthRaster().depth(v,f,m)
        rawfile=Path(root)/"raw.npz"
        yy,xx=np.ogrid[:HEIGHT,:WIDTH]
        cx,cy=CAMERA["roi_center"];rx,ry=CAMERA["roi_radii"]
        mask=((xx+.5-cx)/rx)**2+((yy+.5-cy)/ry)**2<=1
        np.savez_compressed(rawfile,depth=raw,roi=mask)
        report=replay(Path(root)/"dual-grid-roi"/"converter-input-output.npz",rawfile,Path(root)/"replay")
        if not report["crop_validated"] or not report["oriented_triangle_multisets_match"] or report["cpu_vs_gpu"]["pixels_over_tolerance"] or report["max_vertex_delta"]!=0:
            raise RuntimeError("ROI capture/replay self-test failed: "+str(report))
    return True


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("raw_depth",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--library",type=Path)
    args=parser.parse_args()
    print(json.dumps(replay(args.capture,args.raw_depth,args.output,DepthRaster(args.library)),indent=2))


if __name__=="__main__":
    main()
