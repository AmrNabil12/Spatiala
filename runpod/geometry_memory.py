"""Two-pass weighted quad assembly using the original global hash and split rule."""
import os
import logging
import torch

LOG = logging.getLogger(__name__)

def weighted_faces(coords, flags, weights, offsets, split1, split2, hashmap, lookup, grid, chunk=None):
    chunk = int(os.getenv("SPATIALA_GEOMETRY_CHUNK_ROWS", "131072")) if chunk is None else chunk
    if chunk < 1:
        raise ValueError("geometry chunk must be positive")
    verify = os.getenv("SPATIALA_GEOMETRY_PRESERVE") == "1"
    summary = {"active_voxels":len(coords),"predicted_intersections":0,"missing_corner_quads":0,
               "outside_grid_quads":0,"valid_quads":0,"lookup_mismatch":0}
    bounds = torch.tensor(grid,dtype=coords.dtype,device=coords.device)
    localize = verify and os.getenv("SPATIALA_GEOMETRY_LOCALIZE","1")=="1"
    valid_flags = torch.zeros_like(flags,dtype=torch.bool) if localize else None
    bins = 16
    missing_hist = torch.zeros(bins**3,dtype=torch.int64,device=coords.device) if localize else None
    if verify:
        # Verify key identity for every active row, catching duplicate coords,
        # out-of-grid coords and native hash collision/overflow issues.
        for start in range(0,len(coords),chunk):
            block=coords[start:start+chunk]
            if not bool(((block>=0)&(block<bounds)).all().item()):
                raise ValueError("Dual-grid active coordinate outside declared grid")
            keys=torch.cat((torch.zeros_like(block[:,:1]),block),dim=1)
            got=lookup(*hashmap,keys,*grid).long()
            expected=torch.arange(start,start+len(block),device=coords.device)
            if not bool((got.reshape(-1)==expected).all().item()):
                raise ValueError("Dual-grid hash identity mismatch or duplicate active coordinates")
    def quads(start, count=False):
        end = min(start + chunk, len(coords))
        # Boolean indexing preserves stock voxel-major, axis-minor order.
        neighbors = (coords[start:end, None, None, :] + offsets)[flags[start:end]]
        if verify:
            inside=((neighbors>=0)&(neighbors<bounds)).all(dim=2).all(dim=1)
            if count:
                summary["predicted_intersections"]+=len(neighbors)
                summary["outside_grid_quads"]+=int((~inside).sum().item())
            neighbors=neighbors[inside]
        if not len(neighbors):
            return coords.new_empty((0, 4), dtype=torch.int32)
        keys = torch.cat((torch.zeros_like(neighbors.reshape(-1, 3)[:, :1]),
                          neighbors.reshape(-1, 3)), dim=1)
        indices = lookup(*hashmap, keys, *grid).reshape(-1, 4).int()
        valid=(indices != 0xffffffff).all(dim=1)
        if verify:
            found=indices[valid].long()
            if len(found) and (not bool(((found>=0)&(found<len(coords))).all().item())
                    or not bool((coords[found]==neighbors[valid]).all().item())):
                raise ValueError("Dual-grid lookup returned incorrect corner coordinates")
            if count:
                summary["missing_corner_quads"]+=int((~valid).sum().item())
                summary["valid_quads"]+=len(found)
                if localize:
                    pairs=flags[start:end].nonzero()[inside]
                    selected=pairs[valid]
                    valid_flags[start+selected[:,0],selected[:,1]]=True
                    bad=pairs[~valid]
                    missing_hist.add_(_spatial_hist(coords[start+bad[:,0]],grid,bins))
        return indices[valid].int()
    counts = []
    for start in range(0, len(coords), chunk):
        counts.append(len(quads(start, count=True)))
    if localize:
        summary["edge_incidence"]=localize_edges(coords,valid_flags,hashmap,lookup,grid,chunk,bins)
        summary["edge_incidence"]["missing_corner_bins"]=_sparse_bins(missing_hist,bins)
        del valid_flags,missing_hist
    # Only the final face tensor is allocated at full size.
    faces = coords.new_empty((sum(counts) * 2, 3), dtype=torch.int32)
    cursor = 0
    for start, count in zip(range(0, len(coords), chunk), counts):
        if not count:
            continue
        indices = quads(start)
        if len(indices) != count:
            raise RuntimeError("Geometry hash lookup changed between passes")
        w = weights[indices]
        part = torch.where(w[:, 0] * w[:, 2] > w[:, 1] * w[:, 3],
                           indices[:, split1], indices[:, split2]).reshape(-1, 3)
        faces[cursor:cursor + count * 2].copy_(part)
        cursor += count * 2
        del indices, w, part
    if verify:
        LOG.info("Dual-grid validation: %s",summary)
        if __package__:
            from .geometry_audit import record
        else:
            from geometry_audit import record
        record("dual_grid",summary)
    return faces


def _spatial_hist(coords,grid,bins):
    bounds=torch.tensor(grid,device=coords.device,dtype=torch.int64)
    ijk=(coords.long()*bins//bounds).clamp(0,bins-1)
    ids=(ijk[:,0]*bins+ijk[:,1])*bins+ijk[:,2]
    return torch.bincount(ids,minlength=bins**3)


def _sparse_bins(hist,bins):
    return [{"bin":[i//(bins*bins),(i//bins)%bins,i%bins],"count":int(n)}
            for i,n in enumerate(hist.cpu().tolist()) if n]


def localize_edges(coords,valid_flags,hashmap,lookup,grid,chunk,bins=16):
    """Count the incidence of every axis-aligned dual edge exactly.

    A dual edge along d can belong to four quads: the two plane normals
    n != d, each at c or c-e_k for the remaining axis k. Diagonals of
    unique quads have incidence two and cannot cause non-manifold edges.
    Does not mutate logits, faces, coordinates or material voxels.
    """
    hist=torch.zeros(bins**3,dtype=torch.int64,device=coords.device)
    boundary=torch.zeros_like(hist)
    counts=torch.zeros(5,dtype=torch.int64,device=coords.device)
    for start in range(0,len(coords),chunk):
        c=coords[start:start+chunk]
        here=valid_flags[start:start+len(c)]
        prev=[]
        for k in range(3):
            p=c.clone()
            p[:,k]-=1
            inside=p[:,k]>=0
            keys=torch.cat([torch.zeros_like(p[inside,:1]),p[inside]],dim=1)
            other=torch.zeros_like(here)
            if len(keys):
                ix=lookup(*hashmap,keys,*grid).long().reshape(-1)
                found=ix!=0xffffffff
                # Reject unexpected negative, out-of-range or wrong-coordinate lookup.
                if len(ix[found]):
                    if not bool(((ix[found]>=0)&(ix[found]<len(coords))).all().item()):
                        raise RuntimeError("Invalid incident-edge neighbor index")
                    if not bool((coords[ix[found]]==p[inside][found]).all().item()):
                        raise RuntimeError("Incorrect incident-edge neighbor coordinate")
                inside_rows=inside.nonzero().flatten()
                other[inside_rows[found]]=valid_flags[ix[found]]
            prev.append(other)
        for d in range(3):
            degree=torch.zeros(len(c),dtype=torch.int32,device=c.device)
            for n in range(3):
                if n==d:
                    continue
                k=3-d-n
                degree+=here[:,n].int()+prev[k][:,n].int()
            counts.add_(torch.bincount(degree.long(),minlength=5))
            hist.add_(_spatial_hist(c[degree>2],grid,bins))
            boundary.add_(_spatial_hist(c[degree==1],grid,bins))
        if __package__:
            from .device_memory import check_active_budget
        else:
            from device_memory import check_active_budget
        check_active_budget()
    c=counts.cpu().tolist()
    return {"bin_grid":[bins]*3,"coordinate_system":"decoded voxel xyz; bin i spans i*grid/bins to (i+1)*grid/bins",
            "axis_edges_incidence_1_to_4":c[1:],"boundary_axis_edges":c[1],
            "nonmanifold_axis_edges":c[3]+c[4],"nonmanifold_bins":_sparse_bins(hist,bins),
            "boundary_bins":_sparse_bins(boundary,bins)}
