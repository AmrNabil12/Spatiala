"""GPU Test 2: read-only, camera-configured upstream evidence.

No change to weights, sampling, subdivision thresholds, conversion or export.
Capture exact rows on CPU; all omissions are explicit. The existing Test 1
manifest and 256 MiB profile budget still apply.
"""
from __future__ import annotations

import inspect
import numpy as np

if __package__:
    from .cavity_probe import Observer, digest
    from .cavity_depth import encode
    from .dual_grid_roi import OFFSETS, SPLIT1, SPLIT2, canonical, compare_depth, keys
    from .decoder_evidence import children
else:
    from cavity_probe import Observer, digest
    from cavity_depth import encode
    from dual_grid_roi import OFFSETS, SPLIT1, SPLIT2, canonical, compare_depth, keys
    from decoder_evidence import children

BATCH = 65536
MAX_ROWS = 1500000
MAX_FACES = 4000000
MAX_FULL_BYTES = 64 * 1024**2
HALO = 6.0


def host(x):
    return x.detach().cpu().contiguous().numpy() if hasattr(x, "detach") else np.ascontiguousarray(x)


def windows(config):
    return [(v.matrix("upstream"), *v.size, v.near, v.far) for v in config.views]


def select(coords, grid, views, halo=HALO):
    """Conservative union of crop/clip prisms, expanded in voxel units.

    Use voxel anchors, not inferred vertices. The decoder's allowed offsets
    [-.5, 1.5] and one-cell quad neighbors fit within the six-cell halo.
    """
    if grid <= 0 or coords.ndim != 2 or coords.shape[1] not in (3, 4):
        raise ValueError("Invalid spatial field")
    xyz = coords[:, -3:]
    if not np.issubdtype(xyz.dtype, np.integer) or np.any(xyz < 0) or np.any(xyz >= grid):
        raise ValueError("Coordinates outside declared grid")
    world = xyz.astype(np.float64)/grid - .5
    keep = np.zeros(len(xyz), dtype=bool)
    for matrix, w, h, near, far in views:
        q = world @ matrix[:, :3].T + matrix[:, 3]
        pad = np.abs(matrix[:, :3]).sum(axis=1) * halo/grid
        keep |= ((q[:, 0] >= -pad[0]) & (q[:, 0] <= w+pad[0])
                 & (q[:, 1] >= -pad[1]) & (q[:, 1] <= h+pad[1])
                 & (q[:, 2] >= near-pad[2]) & (q[:, 2] <= far+pad[2]))
    return keep


def subset(coords, grid, views, **fields):
    """Read contiguous slices only; never allocate a CUDA gather or retain CUDA tensors."""
    parts = {k: [] for k in ("row_ids", "coords", *fields)}
    total = 0
    if any(len(x) != len(coords) for x in fields.values()):
        raise ValueError("Field/coordinate row mismatch")
    for start in range(0, len(coords), BATCH):
        end = min(start+BATCH, len(coords))
        c = host(coords[start:end])
        keep = select(c, grid, views)
        if not keep.any():
            continue
        ids = np.flatnonzero(keep)
        total += len(ids)
        if total > MAX_ROWS:
            raise ValueError("ROI row cap exceeded; no truncated evidence")
        parts["row_ids"].append((ids+start).astype(np.int32))
        parts["coords"].append(c[keep])
        for name, value in fields.items():
            parts[name].append(host(value[start:end])[keep])
    if not total:
        return dict(row_ids=np.empty(0, np.int32), coords=host(coords[:0]),
                    **{k: host(v[:0]) for k,v in fields.items()})
    return {k: np.concatenate(v) for k,v in parts.items()}


def full(**fields):
    size = sum(int(np.prod(x.shape))*int(x.element_size() if hasattr(x, "element_size") else x.dtype.itemsize)
               for x in fields.values())
    if size > MAX_FULL_BYTES:
        raise ValueError("Full checkpoint exceeds 64 MiB")
    return {k: host(x) for k,x in fields.items()}


def converter_capture(fn, args, kw, result, views):
    a = inspect.signature(fn).bind(*args, **kw)
    a.apply_defaults()
    a = a.arguments
    grid = int(a["grid_size"])
    if (a["train"] or a["voxel_size"] is not None or a["split_weight"] is None
            or not np.array_equal(np.asarray(a["aabb"]), [[-.5]*3,[.5]*3])):
        raise ValueError("Unsupported converter contract")
    c, d, f, w = (a[k] for k in ("coords","dual_vertices","intersected_flag","split_weight"))
    v, faces = result
    n = len(c)
    if n > 100000000 or len(v) != n or tuple(c.shape) != (n,3) or tuple(d.shape) != (n,3) or tuple(f.shape) != (n,3) or tuple(w.shape) != (n,1):
        raise ValueError("Unexpected converter shape/index contract")
    if len(faces) > 200000000:
        raise ValueError("Unexpected face count")
    # Verify the bound globally, not only inside the selected window.
    for start in range(0,n,BATCH):
        x = host(d[start:start+BATCH])
        if not np.isfinite(x).all() or np.any(x < -.5) or np.any(x > 1.5):
            raise ValueError("Dual vertex outside halo assumptions")
    out = subset(c, grid, views, dual_vertices=d, intersected_flag=f, split_weight=w, gpu_vertices=v)
    if not len(out["coords"]):
        raise ValueError("Empty converter ROI")
    if (out["coords"].dtype != np.int32 or out["dual_vertices"].dtype != np.float32
            or out["intersected_flag"].dtype != np.bool_ or out["split_weight"].dtype != np.float32
            or out["gpu_vertices"].dtype != np.float32):
        raise ValueError("Unexpected converter dtype")
    lookup = np.full(n,-1,np.int32)
    lookup[out["row_ids"]] = np.arange(len(out["row_ids"]),dtype=np.int32)
    parts, total = [], 0
    for start in range(0,len(faces),BATCH):
        face = host(faces[start:start+BATCH])
        if not np.issubdtype(face.dtype,np.integer) or np.any(face < 0) or np.any(face >= n):
            raise ValueError("Invalid native index")
        local = lookup[face]
        local = local[(local>=0).all(axis=1)]
        total += len(local)
        if total > MAX_FACES:
            raise ValueError("ROI face cap exceeded; no truncated evidence")
        if len(local):
            parts.append(local)
    out.update(gpu_faces=np.concatenate(parts) if parts else np.empty((0,3),np.int32),
               grid=np.array(grid), source_rows=np.array(n), source_faces=np.array(len(faces)))
    return out


class UpstreamObserver(Observer):
    def __init__(self, trace, cuda):
        super().__init__(trace,cuda)
        self.windows = windows(trace.config)
        self.high_grid = None
        self.entries = {}
        self.errors = {}
        self.expected = set(("conditioning_512","conditioning_1024","sparse_logits",
                             "sparse_coords","shape_low","cascade_upsample","shape_high",
                             "raw_field","converter"))
        self.levels = 0

    def save_checkpoint(self, name, fn, **meta):
        try:
            if name in self.entries or name in self.errors:
                raise ValueError("Duplicate observation")
            data = fn()
            file = "upstream-"+name+".npz"
            self.trace.arrays(file, **data)
            self.entries[name] = dict(file=file, **meta, arrays={
                k: dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in data.items()})
        except Exception as error:
            self.errors[name] = str(error)[:300]

    def sparse(self, row, coords, grid, feats=None, fields=None):
        # The old capture used a 100k all-view cell cap. Test 2 instead records
        # exact paired converter inputs/outputs with a proven larger halo.
        super().sparse(row,coords,grid,feats=feats,fields=None)
        if fields is not None:
            row["evidence_file"] = "upstream-converter.npz"

    def observe(self,label,fn,*args,**kw):
        if label == "upsample" and "cascade" in self.stack:
            low = args[0]
            self.save_checkpoint("shape_low",lambda:full(coords=low.coords,feats=low.feats),grid=self.low_grid)
            steps = args[1] if len(args)>1 else kw["upsample_times"]
            self.expected.update("upsample_sub_%d"%i for i in range(int(steps)))
        result = super().observe(label,fn,*args,**kw)
        if label == "condition":
            self.save_checkpoint("conditioning_"+str(args[1]),
                                 lambda:full(**{k:v for k,v in result.items() if hasattr(v,"shape")}))
        elif label == "sparse_structure":
            self.save_checkpoint("sparse_coords",lambda:full(coords=result),grid=self.low_grid)
        elif label == "upsample" and "cascade" in self.stack:
            self.save_checkpoint("cascade_upsample",lambda:full(coords=result),grid=self.low_grid*2**int(steps))
        elif label == "cascade":
            latent,res = result
            self.high_grid = int(res)//16
            self.save_checkpoint("shape_high",lambda:full(coords=latent.coords,feats=latent.feats),
                                 grid=self.high_grid,resolution=int(res))
        elif label == "converter":
            self.save_checkpoint("converter",lambda:converter_capture(fn,args,kw,result,self.windows))
        return result

    def install(self,cleanup,pipeline,mesh,cu,remeshing,decoder):
        super().install(cleanup,pipeline,mesh,cu,remeshing,decoder)
        shape = pipeline.models["shape_slat_decoder"]
        self.levels = len(shape.blocks)-1
        self.expected.update("shape_sub_%d"%i for i in range(self.levels))

        def sparse_logits(mod,args,out):
            self.save_checkpoint("sparse_logits",lambda:full(logits=out))
        cleanup.callback(pipeline.models["sparse_structure_decoder"].register_forward_hook(sparse_logits).remove)

        def subdiv(level):
            def capture(mod,args,out):
                phase = "upsample" if "upsample" in self.stack else "shape"
                grid = (self.low_grid if phase=="upsample" else self.high_grid)
                name = "%s_sub_%d"%(phase,level)
                if grid is None:
                    self.errors[name] = "Grid not established"
                    return
                grid *= 2**level
                def collect():
                    child, sub = out
                    if tuple(sub.feats.shape) != (len(sub.coords),8):
                        raise ValueError("Expected eight child logits per parent")
                    data = subset(sub.coords,grid,self.windows,logits=sub.feats)
                    actual = subset(child.coords,grid*2,self.windows)
                    data.update(child_coords=actual["coords"],child_row_ids=actual["row_ids"],
                                source_parents=np.array(len(sub.coords)),source_children=np.array(len(child.coords)))
                    return data
                self.save_checkpoint(name,collect,grid=grid)
            return capture
        for i, stage in enumerate(shape.blocks[:-1]):
            block = stage[-1]
            if not getattr(block,"pred_subdiv",False):
                self.errors["shape_sub_%d"%i] = "Unexpected decoder subdivision block"
                continue
            cleanup.callback(block.register_forward_hook(subdiv(i)).remove)

        def raw_field(mod,args,out):
            if self.high_grid is None:
                self.errors["raw_field"] = "High grid not established"
                return
            grid = self.high_grid*2**self.levels
            def collect():
                if tuple(out.feats.shape) != (len(out.coords),7):
                    raise ValueError("Expected seven preactivation channels")
                return subset(out.coords,grid,self.windows,raw=out.feats)
            self.save_checkpoint("raw_field",collect,grid=grid)
        cleanup.callback(shape.output_layer.register_forward_hook(raw_field).remove)

    def finish_upstream(self):
        missing = sorted(self.expected-set(self.entries))
        info = dict(version=1,complete=not missing and not self.errors,
                    missing=missing,errors=self.errors,entries=self.entries,
                    halo_cells=HALO, max_rows=MAX_ROWS, max_faces=MAX_FACES,
                    limitations=["Cell support is not solid occupancy.",
                                 "Conditioning tensors alone cannot establish semantic cavity evidence.",
                                 "This is observational until a controlled intervention is validated."])
        self.trace.save("upstream-summary.json",encode(info),report=True)
        self.record("upstream_evidence",lambda row:row.update(
            complete=info["complete"], missing=missing, errors=self.errors,
            **({} if info["complete"] else {"incomplete":["Test 2 upstream evidence incomplete"]})))


def replay_converter(data):
    """Independent CPU implementation of the weighted inference converter."""
    c,d,flags,w = (data[k] for k in ("coords","dual_vertices","intersected_flag","split_weight"))
    grid = int(data["grid"])
    g = np.array([grid]*3)
    kk = keys(c,g)
    order = np.argsort(kk)
    sk = kk[order]
    if len(sk)==0 or np.any(sk[1:]==sk[:-1]):
        raise ValueError("Empty or duplicate converter coordinates")
    anchor,axis = np.nonzero(flags)
    query = c[anchor,None,:]+OFFSETS[axis]
    qk = keys(query,g)
    pos = np.searchsorted(sk,qk)
    safe = np.minimum(pos,len(sk)-1)
    valid = ((query>=0)&(query<grid)).all(axis=2)
    found = valid & (pos<len(sk)) & (sk[safe]==qk)
    complete = found.all(axis=1)
    neighbors = order[safe[complete]]
    weight = w[neighbors,0]
    split = (weight[:,0]*weight[:,2]) > (weight[:,1]*weight[:,3])
    faces = np.where(split[:,None],neighbors[:,SPLIT1],neighbors[:,SPLIT2]).reshape(-1,3)
    vertices = (c.astype(np.float32)+d)*np.float32(1/grid)-np.float32(.5)
    return vertices,faces,anchor,axis,complete,valid.all(axis=1)


def intersecting_faces(vertices,faces,view):
    """Conservative core crop and near/far bounding-box filter."""
    matrix,w,h,near,far = view
    p = vertices @ matrix[:,:3].T + matrix[:,3]
    chunks=[]
    for start in range(0,len(faces),BATCH):
        f=faces[start:start+BATCH]
        tri=p[f]; lo=tri.min(axis=1); hi=tri.max(axis=1)
        keep=((hi[:,0]>=0)&(lo[:,0]<=w)&(hi[:,1]>=0)&(lo[:,1]<=h)&
              (hi[:,2]>=near)&(lo[:,2]<=far))
        if keep.any():
            chunks.append(f[keep])
    return np.concatenate(chunks) if chunks else np.empty((0,3),np.int32)


def compare_coords(a,b,grid):
    """Coordinate sets, not row ordering. The worker is single-sample only."""
    a,b=np.asarray(a),np.asarray(b)
    if (a.ndim!=2 or b.ndim!=2 or a.shape[1]!=4 or b.shape[1]!=4
            or np.any(a[:,0]!=0) or np.any(b[:,0]!=0)):
        raise ValueError("Expected single-sample coordinates")
    ka,kb=np.unique(keys(a[:,1:],np.array([grid]*3))),np.unique(keys(b[:,1:],np.array([grid]*3)))
    shared=int(np.intersect1d(ka,kb).size)
    return dict(predicted=len(ka),actual=len(kb),missing=len(ka)-shared,unexpected=len(kb)-shared)


def subdivision_check(data,grid,views):
    predicted=children(data["coords"],data["logits"])
    child_grid=grid*2
    # Compare only the unpadded interior: parents for all of these children
    # are included even when the child lies next to a crop/clip boundary.
    p=predicted[select(predicted,child_grid,views,halo=0)]
    a=data["child_coords"]
    a=a[select(a,child_grid,views,halo=0)]
    return compare_coords(p,a,child_grid)


def sparse_check(logits,coords,grid):
    if logits.ndim!=5 or logits.shape[:2]!=(1,1) or len(set(logits.shape[2:]))!=1:
        raise ValueError("Unexpected dense sparse-structure field")
    size=logits.shape[2]
    if size%grid:
        raise ValueError("Nonintegral occupancy pooling")
    q=size//grid
    pooled=logits[0,0].reshape(grid,q,grid,q,grid,q).max(axis=(1,3,5))
    actual=np.argwhere(pooled>0).astype(np.int32)
    return compare_coords(np.column_stack([np.zeros(len(actual),np.int32),actual]),coords,grid)
