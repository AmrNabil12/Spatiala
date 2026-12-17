"""Bounded texture replay input and raw decoder material evidence; no inference changes."""
from contextlib import contextmanager, ExitStack
from functools import wraps
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

MIB = 1024**2
CAP = 1024*MIB
ROI_RESERVE = 128*MIB
CHUNK = 8*MIB

def parse_roi(value):
    bounds = tuple(int(v) for v in value.split(","))
    if len(bounds) != 6 or any(x < 0 or x > 1536 for x in bounds) or any(
            bounds[i] >= bounds[i+3] for i in range(3)):
        raise ValueError("Texture replay ROI must be xmin,ymin,zmin,xmax,ymax,zmax in decoder voxels")
    if np.prod(np.subtract(bounds[3:], bounds[:3]), dtype=np.int64) > 2_000_000:
        raise ValueError("Texture replay ROI exceeds 2 million grid cells")
    return bounds

def host(value):
    import torch
    cpu = value.detach().cpu().contiguous()
    # Preserve the exact BF16 bits instead of silently changing precision.
    if cpu.dtype == torch.bfloat16:
        cpu = cpu.view(torch.uint16)
    return cpu.numpy()

class Capture:
    def __init__(self, directory, bounds, cap=CAP):
        self.root = Path(directory)/"texture-replay"
        self.root.mkdir(parents=True, exist_ok=False)
        self.bounds = bounds
        self.cap = cap
        self.used = 0
        self.report = {"complete": False, "sampler_complete": False, "decoder_complete": False,
                       "roi_complete": False, "roi_xyz_half_open": list(bounds),
                       "arrays": {}, "sparse": {}, "omitted": [],
                       "cache_limitation": "Sparse tensor coordinates, feature bits, scales and explicit shapes are captured; transient spatial/native caches are not serialized. Reconstructed replay requires baseline verification."}
        self.flush()

    def flush(self):
        self.report["raw_array_bytes"] = self.used
        (self.root/"replay-report.json").write_text(json.dumps(self.report, indent=2))

    def tensor(self, name, tensor, reserve=ROI_RESERVE):
        size = tensor.numel()*tensor.element_size()
        if self.used + size + 1024 > self.cap - reserve:
            self.report["omitted"].append({"name":name,"bytes":size,"reason":"capture cap"})
            return False
        shape = tuple(tensor.shape)
        # No full-size GPU clone; at most 8 MiB copied per row batch except for a single large row.
        path = self.root/(name+".npy")
        if tensor.ndim == 0 or not shape[0]:
            np.save(path, host(tensor), allow_pickle=False)
        else:
            stride = max(1, size//shape[0])
            step = max(1, CHUNK//stride)
            first = host(tensor[:min(step,shape[0])])
            dst = np.lib.format.open_memmap(path, mode="w+", dtype=first.dtype, shape=shape)
            dst[:len(first)] = first
            del first
            for start in range(step, shape[0], step):
                dst[start:start+step] = host(tensor[start:start+step])
            dst.flush()
            del dst
        self.used += path.stat().st_size
        self.report["arrays"][name] = {"shape":list(shape),"torch_dtype":str(tensor.dtype),
                                      "bytes":path.stat().st_size}
        return True

    def sparse(self, name, value):
        shape = getattr(value,"_shape",None)
        self.report["sparse"][name] = {
            "explicit_shape":list(shape) if shape is not None else None,
            "scale":[str(v) for v in getattr(value,"_scale",())],
            "cache_keys":[str(k) for k in getattr(value,"_spatial_cache",{}).keys()]}
        self.tensor(name+"_coords",value.coords)
        self.tensor(name+"_feats",value.feats)

    def roi(self, value):
        # Scan the decoder's actual sparse output, not exporter hash lookup results.
        # CPU selection prevents an extra full-volume GPU mask/allocation.
        lo = np.array(self.bounds[:3],np.int32)
        hi = np.array(self.bounds[3:],np.int32)
        coords, feats = value.coords, value.feats
        if coords.ndim != 2 or coords.shape[1] != 4 or len(coords)!=len(feats):
            raise ValueError("Unexpected sparse decoder output")
        self.report["decoded_rows"] = len(coords)
        self.report["decoded_dtype"] = str(feats.dtype)
        self.report["decoded_spatial_shape"] = list(value.spatial_shape)
        cparts, fparts = [], []
        selected = 0
        for start in range(0,len(coords),262144):
            c = host(coords[start:start+262144])
            keep = ((c[:,0]==0)&np.all(c[:,1:]>=lo,axis=1)&np.all(c[:,1:]<hi,axis=1))
            count = int(keep.sum())
            if not count:
                continue
            selected += count
            row_bytes = coords.shape[1]*coords.element_size()+feats.shape[1]*feats.element_size()
            if selected*row_bytes > ROI_RESERVE//2:
                self.report["omitted"].append({"name":"raw_roi","reason":"ROI row cap"})
                return
            cparts.append(c[keep])
            fparts.append(host(feats[start:start+262144])[keep])
        if not cparts:
            self.report["omitted"].append({"name":"raw_roi","reason":"no decoded voxels in ROI"})
            return
        for name,parts in (("raw_roi_coords",cparts),("raw_roi_feats",fparts)):
            data = np.concatenate(parts,axis=0)
            path = self.root/(name+".npy")
            if self.used+data.nbytes+1024 > self.cap:
                self.report["omitted"].append({"name":name,"reason":"capture cap"})
                return
            np.save(path,data,allow_pickle=False)
            self.used += path.stat().st_size
            self.report["arrays"][name] = {"shape":list(data.shape),"numpy_dtype":str(data.dtype),
                                           "bytes":path.stat().st_size}
        self.report["roi_rows"] = selected
        self.report["roi_complete"] = True

@contextmanager
def texture_replay_capture(directory, engine, params):
    if os.getenv("SPATIALA_TEXTURE_REPLAY_CAPTURE","0") != "1":
        yield
        return
    if params.pipeline_type!="1536_cascade" or os.getenv("SPATIALA_TEXTURE_ATTN_MODE","native")!="native":
        raise ValueError("Replay capture requires 1536_cascade and native texture attention")
    bounds = parse_roi(os.environ["SPATIALA_TEXTURE_REPLAY_ROI"])
    trace = Capture(directory,bounds)
    trace.report.update(revision=os.getenv("SPATIALA_REVISION"),global_seed=params.seed,
                        texture_noise_seed=os.getenv("SPATIALA_TEXTURE_NOISE_SEED","original"))
    pipe = engine._pipeline
    sampler = pipe.tex_slat_sampler
    sample_original = sampler.sample
    decode_original = pipe.decode_tex_slat

    @wraps(sample_original)
    def sample(model, noise, *args, **kwargs):
        if trace.report["sampler_complete"]:
            raise RuntimeError("Unexpected repeated texture sampler")
        trace.sparse("effective_noise",noise)
        trace.sparse("shape_condition",kwargs["concat_cond"])
        for key in ("cond","neg_cond"):
            if key in kwargs:
                trace.tensor(key,kwargs[key])
        trace.report["sampler_scalars"] = {k:v for k,v in kwargs.items()
                                           if type(v) in (str,int,float,bool,type(None))}
        result = sample_original(model,noise,*args,**kwargs)
        trace.sparse("sampled_texture_latent",result.samples)
        trace.report["sampler_complete"] = True
        trace.flush()
        return result

    @wraps(decode_original)
    def decode(slat, subs, *args, **kwargs):
        if trace.report["decoder_complete"]:
            raise RuntimeError("Unexpected repeated texture decoder")
        trace.sparse("decoder_latent",slat)
        trace.report["guide_count"] = len(subs)
        for index, guide in enumerate(subs):
            trace.sparse("guide_%02d"%index,guide)
        trace.flush()
        result = decode_original(slat,subs,*args,**kwargs)
        trace.roi(result)
        trace.report["decoder_complete"] = True
        trace.flush()
        return result

    try:
        # This context must be entered before texture_noise_probe so the sample
        # wrapper sees the effective noise after the private-seed intervention.
        with ExitStack() as stack:
            stack.enter_context(patch.object(sampler,"sample",sample))
            stack.enter_context(patch.object(pipe,"decode_tex_slat",decode))
            if os.getenv("SPATIALA_TEXTURE_DECODER_PRECISION","0")=="1":
                if __package__:
                    from .texture_decoder_precision import decoder_precision_probe
                else:
                    from texture_decoder_precision import decoder_precision_probe
                stack.enter_context(decoder_precision_probe(pipe.models["tex_slat_decoder"],trace))
            yield
    finally:
        trace.report["complete"] = bool(trace.report["sampler_complete"] and
                                        trace.report["decoder_complete"] and
                                        trace.report["roi_complete"] and not trace.report["omitted"])
        trace.flush()
