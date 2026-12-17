"""P13 CPU-only checkpoint materialization experiment.
No runtime imports or deployment. Never replace incomplete checkpoints.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import torch
from torch import nn
from safetensors.torch import load_file

class Ineligible(ValueError):
    pass

def tensor_signature(t):
    return (tuple(t.shape),t.dtype,tuple(t.stride()),t.layout)

def prepare(factory, *, allowed_hidden=()):
    """Sequential meta construction, strict conservative eligibility.
    Only exact, explicitly approved generated attributes are permitted.
    """
    with torch.device("meta"):
        model=factory()
    for module in model.modules():
        if module._non_persistent_buffers_set:
            raise Ineligible("nonpersistent buffer")
        if module._load_state_dict_pre_hooks or module._load_state_dict_post_hooks:
            raise Ineligible("load hooks")
        for key,value in vars(module).items():
            if isinstance(value,torch.Tensor):
                if (type(module).__module__,type(module).__name__,key) not in allowed_hidden:
                    raise Ineligible("unregistered tensor: "+key)
                # Reconstruct only with an explicitly approved constructor below.
                raise Ineligible("hidden tensor reconstruction not implemented")
    all_params=list(model.named_parameters(remove_duplicate=False))
    all_buffers=list(model.named_buffers(remove_duplicate=False))
    if len({id(t) for _,t in all_params+all_buffers})!=len(all_params+all_buffers):
        raise Ineligible("tied tensor")
    for name,t in model.state_dict().items():
        if not t.is_meta or t.layout!=torch.strided or not t.is_contiguous():
            raise Ineligible("unexpected layout/device: "+name)
    return model

def materialize(model, checkpoint, method="copy"):
    """Load exactly the checkpoint key set, using destination dtype/stride.
    'copy' owns new CPU storage, 'assign' may retain mmap-backed storage.
    """
    state=load_file(str(checkpoint),device="cpu")
    target=model.state_dict()
    if set(state)!=set(target):
        raise Ineligible("checkpoint key mismatch missing=%r unexpected=%r"%
            (sorted(set(target)-set(state)), sorted(set(state)-set(target))))
    for k,t in target.items():
        src=state[k]
        if tuple(src.shape)!=tuple(t.shape) or src.layout!=t.layout:
            raise Ineligible("checkpoint shape/layout mismatch "+k)
        if not (src.dtype==t.dtype or (src.is_floating_point() and t.is_floating_point())):
            raise Ineligible("unsafe dtype conversion "+k)
    if method=="copy":
        model.to_empty(device="cpu")
        model.load_state_dict(state,strict=True)
    elif method=="assign":
        # Assign only when dtype and layout match constructor metadata.
        # Explicit conversion has exactly the same target dtype as stock copy.
        for k,t in target.items():
            src=state[k]
            if src.dtype!=t.dtype or src.stride()!=t.stride():
                converted=torch.empty_strided(t.shape,t.stride(),dtype=t.dtype,device="cpu")
                converted.copy_(src)
                state[k]=converted
        model.load_state_dict(state,strict=True,assign=True)
    else:
        raise ValueError(method)
    for k,t in model.state_dict().items():
        if t.device.type!="cpu" or tensor_signature(t)!=tensor_signature(target[k]):
            raise RuntimeError("materialization metadata changed "+k)
    return model

def batch_load(jobs,workers=2,method="copy"):
    """Construct sequentially; only independent checkpoint loads run in parallel.
    Return models in original order; any failure prevents returning partial results.
    Caller selects a bounded global intra-op thread count before invocation.
    """
    if workers not in (1,2,4):raise ValueError("workers must be 1,2,4")
    models=[prepare(factory) for factory,path in jobs]
    def one(pair):
        model,(_,path)=pair
        return materialize(model,path,method)
    if workers==1:return [one(p) for p in zip(models,jobs)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one,zip(models,jobs)))

def fingerprint(model):
    """Read all parameter and buffer bytes, not just metadata or sample elements.
    This also forces mmap-backed weight pages to be read during benchmark.
    """
    h=hashlib.sha256();count=0
    for k,t in sorted(model.state_dict().items()):
        h.update(repr((k,tensor_signature(t))).encode())
        raw=t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        h.update(memoryview(raw));count+=raw.nbytes
    grad=[(k,p.requires_grad) for k,p in model.named_parameters()]
    return {"sha256":h.hexdigest(),"bytes":count,"tensors":len(model.state_dict()),"requires_grad":grad}

def stock_load(factory,path):
    model=factory()
    model.load_state_dict(load_file(str(path),device="cpu"),strict=False)
    return model
