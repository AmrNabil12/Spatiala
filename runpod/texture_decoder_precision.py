"""Diagnostic-only trained decoder halo replay. Native output is never replaced."""
from contextlib import contextmanager, ExitStack
from functools import wraps
import itertools
import json
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

MAX_ROWS = 250_000
MIB = 1024**2
DARK = 30/255

def expand(box, n):
    return tuple(max(0,v-n) for v in box[:3])+tuple(v+n for v in box[3:])

def parent(box):
    return tuple(v//2 for v in box[:3])+tuple((v+1)//2 for v in box[3:])

def halo_plan(roi, counts):
    """ConvNeXt radius one; C2S has parent conv and child conv, each radius one."""
    inputs, transitions = [None]*len(counts), [None]*(len(counts)-1)
    inputs[-1] = expand(roi,counts[-1])
    for i in range(len(counts)-2,-1,-1):
        transitions[i] = expand(parent(expand(inputs[i+1],1)),1)
        inputs[i] = expand(transitions[i],counts[i])
    return inputs,transitions

def selected_indices(coords, box):
    lo,hi=np.asarray(box[:3]),np.asarray(box[3:])
    result=[]
    count=0
    for start in range(0,len(coords),262144):
        c=coords[start:start+262144].detach().cpu().numpy()
        sel=np.flatnonzero((c[:,0]==0)&np.all(c[:,1:]>=lo,axis=1)&np.all(c[:,1:]<hi,axis=1))
        count+=len(sel)
        if count>MAX_ROWS:
            raise RuntimeError("Replay row cap exceeded")
        if len(sel):
            result.append(sel+start)
    if not result:
        raise RuntimeError("Empty replay crop")
    return torch.as_tensor(np.concatenate(result),device=coords.device,dtype=torch.long)

def crop(x, box):
    idx=selected_indices(x.coords,box)
    # Fresh cache: full-volume native neighbor maps are invalid for a crop.
    return type(x)(x.feats[idx].contiguous(),x.coords[idx].contiguous(),
                   getattr(x,"_shape",None),scale=x._scale)

def guard(x):
    if len(x.coords)>MAX_ROWS:
        raise RuntimeError("Replay row cap exceeded")
    if x.feats.is_cuda:
        free,_=torch.cuda.mem_get_info(x.feats.device)
        reserved=torch.cuda.memory_reserved(x.feats.device)
        if min(free,48_000_000_000-reserved)<2*1024**3:
            raise RuntimeError("Replay GPU headroom guard")

def reference_conv(module, x):
    """Independent submanifold conv: int64 coordinate lookup, FP32 GEMMs,
    cast output back to the input dtype to retain native rounding if requested."""
    guard(x)
    w=module.weight
    if tuple(w.shape[1:4])!=(3,3,3) or tuple(module.dilation)!=(1,1,1):
        raise ValueError("Unsupported convolution in replay")
    coords=x.coords.to(torch.int64)
    # 2048 lanes cover the decoder's 1536 grid; reject out-of-range coordinates.
    if bool(((coords[:,1:]<0)|(coords[:,1:]>=2048)).any()) or bool((coords[:,0]!=0).any()):
        raise ValueError("Reference lookup requires batch zero and 11-bit xyz")
    xyz=coords[:,1:]
    factors=torch.tensor([2048**2,2048,1],device=coords.device,dtype=torch.int64)
    keys=(xyz*factors).sum(1)
    sorted_keys,order=keys.sort()
    if bool((sorted_keys[1:]==sorted_keys[:-1]).any()):
        raise ValueError("Duplicate sparse coordinates")
    output=torch.empty((len(coords),w.shape[0]),device=x.feats.device,dtype=torch.float32)
    if module.bias is None:
        output.zero_()
    else:
        output.copy_(module.bias.float().expand_as(output))
    # Bounded row chunks prevent large im2col buffers. Each kernel offset
    # is a unique source per output, no unordered atomic scatter reduction.
    for ix,iy,iz in itertools.product(range(3),repeat=3):
        dx,dy,dz=ix-1,iy-1,iz-1
        delta=dx*2048**2+dy*2048+dz
        weight=w[:,ix,iy,iz,:].float().contiguous()
        for start in range(0,len(keys),8192):
            end=min(start+8192,len(keys))
            query=keys[start:end]+delta
            hit=torch.searchsorted(sorted_keys,query).clamp_max(len(keys)-1)
            valid=(sorted_keys[hit]==query)
            for axis,d in enumerate((dx,dy,dz)):
                if d:
                    pos=xyz[start:end,axis]+d
                    valid &= (pos>=0)&(pos<2048)
            dst=valid.nonzero().flatten()
            if len(dst):
                src=order[hit[dst]]
                output[start+dst]+=F.linear(x.feats[src].float(),weight)
    return x.replace(output.to(x.feats.dtype).contiguous())

@contextmanager
def block_mode(block, mode):
    originals=[]
    with ExitStack() as stack:
        try:
            if mode=="reference_fp32":
                for p in block.parameters():
                    if p.dtype in (torch.float16,torch.bfloat16):
                        originals.append((p,p.data))
                        p.data=p.data.float()
            if mode.startswith("reference"):
                for module in block.modules():
                    if type(module).__name__=="SparseConv3d":
                        def conv(x,m=module):
                            return reference_conv(m,x)
                        stack.enter_context(patch.object(module,"forward",conv))
            yield
        finally:
            # Restore original parameter storages, not round-trip casts.
            for p,original in originals:
                p.data=original

def architecture(model, guides):
    if model.training or model.pred_subdiv or len(guides)!=len(model.blocks)-1:
        raise ValueError("Unexpected texture decoder architecture")
    counts=[]
    for i,level in enumerate(model.blocks):
        regular=list(level) if i==len(model.blocks)-1 else list(level)[:-1]
        if any(type(b).__name__!="SparseConvNeXtBlock3d" for b in regular):
            raise ValueError("Unknown decoder receptive field")
        if i<len(model.blocks)-1 and type(level[-1]).__name__!="SparseResBlockC2S3d":
            raise ValueError("Unknown decoder transition")
        for block in level:
            for module in block.modules():
                if type(module).__name__=="SparseConv3d":
                    if tuple(module.weight.shape[1:4])!=(3,3,3) or tuple(module.dilation)!=(1,1,1):
                        raise ValueError("Unsupported kernel radius")
        counts.append(len(regular))
    return counts

def replay(model,x,guides,roi,mode):
    counts=architecture(model,guides)
    inputs,transitions=halo_plan(roi,counts)
    h=crop(x,inputs[0])
    guard(h)
    h=model.from_latent(h)
    h=h.type(torch.float32 if mode=="reference_fp32" else model.dtype)
    rows=[]
    for i,level in enumerate(model.blocks):
        rows.append(len(h.coords))
        for j in range(counts[i]):
            guard(h)
            with block_mode(level[j],mode):
                h=level[j](h)
        if i<len(transitions):
            h=crop(h,transitions[i])
            guide=crop(guides[i],transitions[i])
            if not torch.equal(h.coords,guide.coords):
                raise RuntimeError("Guide coordinate order differs from replay")
            # Bound expanded row count before allocating child feature tensors.
            if int((guide.feats>0).sum())>MAX_ROWS:
                raise RuntimeError("Replay transition row cap exceeded")
            guard(h)
            with block_mode(level[-1],mode):
                h=level[-1](h,subdiv=guide)
            h=crop(h,inputs[i+1])
            del guide
    h=crop(h,roi)
    h=h.type(x.dtype)
    h=h.replace(F.layer_norm(h.feats,h.feats.shape[-1:]))
    h=model.output_layer(h)
    return h,rows

def metrics(a,b):
    delta=np.abs(a.astype(np.float64)-b.astype(np.float64))
    return {"max_abs":float(delta.max()),"mean_abs":float(delta.mean()),
            "p99_abs":float(np.quantile(delta,.99)),
            "baseline_dark":int(np.all(a[:,:3]<=DARK,axis=1).sum()),
            "variant_dark":int(np.all(b[:,:3]<=DARK,axis=1).sum()),
            "dark_mask_disagreements":int(np.count_nonzero(
                np.all(a[:,:3]<=DARK,axis=1)!=np.all(b[:,:3]<=DARK,axis=1)))}

@contextmanager
def decoder_precision_probe(model,trace):
    original=model.forward
    path=trace.root/"precision-report.json"
    report={"complete":False,"roi_xyz_half_open":list(trace.bounds),
            "variants":{},"note":"FP32 promotes stored weights; it cannot recover precision lost in the checkpoint."}
    def save():
        path.write_text(json.dumps(report,indent=2))
    save()
    @wraps(original)
    def observed(x,*args,**kwargs):
        baseline=original(x,*args,**kwargs)
        # Baseline returned verbatim even if a bounded diagnostic fails.
        prior=torch.backends.cuda.matmul.allow_tf32
        try:
            guides=kwargs.get("guide_subs")
            if guides is None:
                raise ValueError("Texture guide subdivisions not supplied by keyword")
            idx=selected_indices(baseline.coords,trace.bounds)
            coords=baseline.coords[idx].detach().cpu().numpy()
            values=(baseline.feats[idx]*0.5+0.5).detach().float().cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite baseline material")
            np.save(trace.root/"precision_coords.npy",coords,allow_pickle=False)
            np.save(trace.root/"precision_baseline.npy",values,allow_pickle=False)
            report["rows"]=len(coords)
            report["architecture_counts"]=architecture(model,guides)
            report["native_torso_dtype"]=str(model.dtype)
            for mode in ("native","reference_native","reference_fp32"):
                start=time.monotonic()
                try:
                    torch.backends.cuda.matmul.allow_tf32=prior if mode=="native" else False
                    if x.feats.is_cuda:
                        torch.cuda.empty_cache()
                    result,rows=replay(model,x,guides,trace.bounds,mode)
                    actual=result.coords.detach().cpu().numpy()
                    if not np.array_equal(actual,coords):
                        raise RuntimeError("Replay ROI coordinate mismatch")
                    material=(result.feats*0.5+0.5).detach().float().cpu().numpy()
                    if not np.isfinite(material).all():
                        raise ValueError("Nonfinite replay material")
                    np.save(trace.root/("precision_"+mode+".npy"),material,allow_pickle=False)
                    report["variants"][mode]={"status":"ok","rows_per_level":rows,
                                               "seconds":time.monotonic()-start,**metrics(values,material)}
                    del result,actual,material
                except Exception as error:
                    report["variants"][mode]={"status":"failed","error_type":type(error).__name__,
                                              "error":str(error)[:300]}
                    # Do not attempt later variants after a native control failure.
                    if mode=="native":
                        break
                finally:
                    save()
            report["complete"]=all(report["variants"].get(m,{}).get("status")=="ok"
                                   for m in ("native","reference_native","reference_fp32"))
        except Exception as error:
            report["error_type"]=type(error).__name__
            report["error"]=str(error)[:300]
        finally:
            torch.backends.cuda.matmul.allow_tf32=prior
            save()
        return baseline
    with patch.object(model,"forward",observed):
        yield
