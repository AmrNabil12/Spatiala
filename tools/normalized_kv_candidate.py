"""P39 cache normalized cross-attention keys inside the original KV allocation.
Keep projection, normalization, attention backend, V layout and K output layout."""
import torch
from torch import nn
from inference_cpu_candidates import _SAMPLE,memo,cacheable,version

def packed_normalized(module,context):
    scope=_SAMPLE.get()
    linear=module.to_kv;norm=module.k_rms_norm
    if (scope is None or not cacheable(context) or context.ndim!=3 or module.training
        or type(linear) is not nn.Linear or type(norm).__name__!="SparseMultiHeadRMSNorm"
        or norm.training or linear.training or version(linear.weight) is None
        or (linear.bias is not None and version(linear.bias) is None)
        or version(norm.gamma) is None
        or any(m._forward_hooks or m._forward_pre_hooks for m in (linear,norm))
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks):
        return None
    key=("p39_norm_kv",id(module),id(context),version(context),context.device,
         id(linear.weight),version(linear.weight),linear.weight.dtype,linear.weight.device,
         id(linear.bias),version(linear.bias) if linear.bias is not None else None,
         id(norm.gamma),version(norm.gamma),norm.gamma.dtype,norm.gamma.device,
         norm.scale,module.num_heads,module.head_dim)
    def compute():
        kv=module._fused_pre(linear(context),num_fused=2)
        k,v=kv.unbind(dim=-3)
        # This projection is new and private, never inserted into the raw
        # KV cache. The only consumer of K is the normalized attention path.
        k.copy_(norm(k))
        return kv
    return memo(scope,key,(context,module),compute)

def unpack(packed):
    k,v=packed.unbind(dim=-3)
    # Stock RMSNorm materializes a contiguous K, while V is a strided view
    # into the projection. Retain those exact layouts for FlashAttention.
    return k.clone(memory_format=torch.contiguous_format),v

def patch(src):
    start=src.index("            q = self._linear(self.to_q, x)")
    end=src.index("        h = self._reshape_chs(h, (-1,))",start)
    old=src[start:end]
    assert "projected_condition" in old and old.count("k = self.k_rms_norm(k)")==1
    anchor="            import os\n"
    assert old.count(anchor)==1
    i=old.index(anchor)+len(anchor)
    new=old[:i]+'''            normalized = None
            if (os.getenv("SPATIALA_NORMALIZED_KV_CACHE")=="1" and self.qk_rms_norm
                    and os.getenv("SPATIALA_CROSS_KV_CACHE")=="1" and type(context) is torch.Tensor):
                from normalized_kv_candidate import packed_normalized,unpack
                normalized = packed_normalized(self,context)
            if normalized is not None:
                q = self.q_rms_norm(q)
                k,v = unpack(normalized)
                h = sparse_scaled_dot_product_attention(q,k,v)
            else:
'''+''.join("    "+line if line.strip() else line for line in old[i:].splitlines(keepends=True))
    out=src[:start]+new+src[end:]
    compile(out,"modules.py","exec");return out
