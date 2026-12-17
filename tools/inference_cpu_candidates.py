"""Experimental exact-operation candidates; not imported by deployed workers."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch import nn

_PAIR = ContextVar("p5_subdivision_pair", default=None)
_SAMPLE = ContextVar("p6_sampling_scope", default=None)

@contextmanager
def subdivision_pair():
    token = _PAIR.set({})
    try:
        yield
    finally:
        _PAIR.reset(token)

def version(t):
    try:
        return t._version
    except RuntimeError:
        return None

def subdivision_plan(coords, mask, factor):
    """Same row-major nonzero ordering, remove two repeat_interleave operations."""
    active = mask.nonzero()
    idx, subidx = active[:, 0].contiguous(), active[:, -1].contiguous()
    new_coords = coords.detach().index_select(0, idx)
    new_coords[:, 1:] *= factor
    for i in range(coords.shape[-1] - 1):
        new_coords[:, i+1] += subidx // factor**i % factor
    return new_coords, idx, subidx

def paired_subdivision_plan(coords, mask, factor):
    cache = _PAIR.get()
    cv, mv = version(coords), version(mask)
    if cache is None or torch.is_grad_enabled() or cv is None or mv is None:
        return subdivision_plan(coords, mask, factor)
    # Hold strong references, compare versions and identity, scope to one block.
    key = (id(coords), cv, id(mask), mv, factor)
    entry = cache.get(key)
    if entry is None:
        entry = (coords, mask, subdivision_plan(coords, mask, factor))
        cache[key] = entry
    return entry[2]

@contextmanager
def sampling_cache(max_bytes=128*1024**2):
    scope = {"entries": {}, "bytes": 0, "limit": max_bytes, "hits": 0, "misses": 0}
    token = _SAMPLE.set(scope)
    try:
        yield scope
    finally:
        scope["entries"].clear()
        _SAMPLE.reset(token)

def cacheable(x):
    return (type(x) is torch.Tensor and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled(x.device.type)
            and version(x) is not None)

def memo(scope, key, inputs, compute):
    entry = scope["entries"].get(key)
    if entry is not None:
        scope["hits"] += 1
        return entry[1]
    scope["misses"] += 1
    result = compute()
    size = result.numel() * result.element_size()
    # Count retained tensors conservatively; no cache growth beyond cap.
    size += sum(t.numel()*t.element_size() for t in inputs if type(t) is torch.Tensor)
    if scope["bytes"] + size <= scope["limit"]:
        scope["entries"][key] = (inputs, result)
        scope["bytes"] += size
    return result

def cast_condition(context, dtype, original_cast):
    scope = _SAMPLE.get()
    if scope is None or not cacheable(context) or context.dtype == dtype:
        return original_cast(context, dtype)
    key = ("cast", id(context), version(context), dtype, context.device)
    return memo(scope, key, (context,), lambda: original_cast(context, dtype))

def projected_condition(linear, context):
    scope = _SAMPLE.get()
    if (scope is None or not cacheable(context) or type(linear) is not nn.Linear
        or linear.training or linear._forward_hooks or linear._forward_pre_hooks
        or version(linear.weight) is None
        or (linear.bias is not None and version(linear.bias) is None)):
        return linear(context)
    key = ("kv", id(linear), id(context), version(context),
           id(linear.weight), version(linear.weight), linear.weight.device,
           linear.weight.dtype, id(linear.bias), version(linear.bias) if linear.bias is not None else None)
    # Count context and result, not model weights which are already resident.
    return memo(scope, key, (context, linear), lambda: linear(context))

def single_batch_operand(x, operand):
    """Existing broadcast-to-shape, but no materialized per-token copy for B=1."""
    expanded = torch.broadcast_to(operand, x.shape)
    if x.shape[0] == 1:
        return expanded
    return expanded[x.batch_boardcast_map]

def meta_load_complete(factory, state):
    """Restricted prototype: only fully covered checkpoint, no hidden meta tensors.
    Returns None for ineligible model; caller must use stock construction. This is
    not a runtime replacement: successful meta load skips constructor RNG draws.
    """
    with torch.device("meta"):
        model = factory()
    target = model.state_dict()
    if target.keys() != state.keys():
        return None
    # Require complete schema and matching shapes; preserve constructor dtype.
    for name, t in target.items():
        s = state[name]
        if t.shape != s.shape or t.layout != torch.strided or s.layout != torch.strided:
            return None
    # Veto any unregistered tensor attributes (e.g. deterministic RoPE frequencies),
    # nonpersistent buffers, tied parameters, or unusual tensor layouts.
    for m in model.modules():
        if m._non_persistent_buffers_set:
            return None
        for k, v in vars(m).items():
            if isinstance(v, torch.Tensor) and v.is_meta:
                return None
    params = list(model.named_parameters(remove_duplicate=False))
    if len({id(p) for _,p in params}) != len(params):
        return None
    model.to_empty(device="cpu")
    model.load_state_dict(state, strict=True)
    for name,t in model.state_dict().items():
        if t.dtype != target[name].dtype or t.stride() != target[name].stride():
            raise RuntimeError("destination metadata changed: "+name)
    return model
