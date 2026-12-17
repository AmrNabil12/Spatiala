"""Opt-in inference source transformations for CPU validation.
Not wired into any Dockerfile. The deployable overlay must verify inherited source
before applying these changes. Training and disabled flag paths stay stock.
"""
import os
from pathlib import Path

def one(source,old,new):
    if source.count(old)!=1:
        raise ValueError("Unexpected source anchor: "+old[:100])
    return source.replace(old,new,1)

def patch_spatial(source):
    old="""                sub = subdivision.feats         # [N, self.factor ** DIM]
                N_leaf = sub.sum(dim=-1)"""
    new="""                sub = subdivision.feats         # [N, self.factor ** DIM]
                import os
                if (os.getenv("SPATIALA_C2S_INDEX_REUSE") == "1" and not self.training
                        and not torch.is_grad_enabled() and sub.dtype == torch.bool):
                    from inference_cpu_candidates import paired_subdivision_plan
                    new_coords, idx, subidx = paired_subdivision_plan(x.coords, sub, self.factor)
                else:
                    N_leaf = sub.sum(dim=-1)"""
    source=one(source,old,new)
    start=source.index("                # [N]\n",source.index("class SparseChannel2Spatial")) if "                # [N]\n" in source[source.index("class SparseChannel2Spatial"):] else -1
    # The original comment after the sum is on its own line. Indent the rest
    # of the original mapping body under the fallback branch.
    old="""                subidx = sub.nonzero()[:, -1]
                new_coords = x.coords.clone().detach()
                new_coords[:, 1:] *= self.factor
                new_coords = torch.repeat_interleave(new_coords, N_leaf, dim=0, output_size=subidx.shape[0])
                for i in range(DIM):
                    new_coords[:, i+1] += subidx // self.factor ** i % self.factor
                idx = torch.repeat_interleave(torch.arange(x.coords.shape[0], device=x.device), N_leaf, dim=0, output_size=subidx.shape[0])"""
    return one(source,old,"\n".join("    "+l for l in old.splitlines()))

def patch_decoder(source):
    start=source.index("class SparseResBlockC2S3d(nn.Module):")
    end=source.index("class SparseConvNeXtBlock3d",start)
    body=source[start:end]
    body=one(body,"""        h = self.updown(h, subdiv_binarized)
        x = self.updown(x, subdiv_binarized)""","""        import os
        if (os.getenv("SPATIALA_C2S_INDEX_REUSE") == "1" and not self.training
                and not torch.is_grad_enabled()):
            from inference_cpu_candidates import subdivision_pair
            with subdivision_pair():
                h = self.updown(h, subdiv_binarized)
                x = self.updown(x, subdiv_binarized)
        else:
            h = self.updown(h, subdiv_binarized)
            x = self.updown(x, subdiv_binarized)""")
    return source[:start]+body+source[end:]

def patch_sparse(source):
    start=source.index("class SparseTensor(")
    body=source[start:]
    body=one(body,"""                other = other[self.batch_boardcast_map]""","""                import os
                if (os.getenv("SPATIALA_SPARSE_BATCH_BROADCAST") != "1"
                        or torch.is_grad_enabled() or self.shape[0] != 1):
                    other = other[self.batch_boardcast_map]""")
    return source[:start]+body

def patch_attention(source):
    return one(source,"            kv = self._linear(self.to_kv, context)","""            import os
            if os.getenv("SPATIALA_CROSS_KV_CACHE") == "1" and type(context) is torch.Tensor:
                from inference_cpu_candidates import projected_condition
                kv = projected_condition(self.to_kv, context)
            else:
                kv = self._linear(self.to_kv, context)""")

def patch_flow(source):
    return one(source,"        cond = manual_cast(cond, self.dtype)","""        import os
        if os.getenv("SPATIALA_CROSS_KV_CACHE") == "1":
            from inference_cpu_candidates import cast_condition
            cond = cast_condition(cond, self.dtype, manual_cast)
        else:
            cond = manual_cast(cond, self.dtype)""")

def patch_sampler(source):
    # Requires the already verified retain_history patch from memory_only.py.
    # Preserve SparseTensor cache merge semantics: skip unused predictions only
    # for ordinary dense tensors or when sparse operands share the exact cache.
    old="""        for t, t_prev in tqdm(t_pairs, desc=tqdm_desc, disable=not verbose):
            out = self.sample_once(model, sample, t, t_prev, cond, **kwargs)
            sample = out.pred_x_prev
            if retain_history:
                ret.pred_x_t.append(out.pred_x_prev)
                ret.pred_x_0.append(out.pred_x_0)
            else:
                # Pipeline consumers read only .samples. Keep all Euler/CFG math.
                del out"""
    new="""        import os
        from contextlib import nullcontext
        use_cache = os.getenv("SPATIALA_CROSS_KV_CACHE") == "1"
        if use_cache:
            from inference_cpu_candidates import sampling_cache
            budget = int(os.getenv("SPATIALA_CROSS_KV_CACHE_MIB", "128"))
            if not 0 <= budget <= 512:
                raise ValueError("SPATIALA_CROSS_KV_CACHE_MIB must be 0..512")
            scope = sampling_cache(budget * 1024**2)
        else:
            scope = nullcontext()
        final_fast = (not retain_history and os.getenv("SPATIALA_FINAL_EULER_ONLY") == "1"
                      and type(self) in (FlowEulerSampler, FlowEulerCfgSampler, FlowEulerGuidanceIntervalSampler))
        with scope:
            for t, t_prev in tqdm(t_pairs, desc=tqdm_desc, disable=not verbose):
                if final_fast:
                    pred_v = self._inference_model(model, sample, t, cond, **kwargs)
                    assert sample.shape == pred_v.shape
                    same_sparse_cache = (type(sample) is type(pred_v)
                        and type(sample).__name__ == "SparseTensor"
                        and getattr(sample, "_spatial_cache", None) is getattr(pred_v, "_spatial_cache", object()))
                    if not (type(sample) is torch.Tensor and type(pred_v) is torch.Tensor) and not same_sparse_cache:
                        # The unused arithmetic in stock Euler can merge sparse
                        # caches. Do it when that effect has not been ruled out.
                        self._v_to_xstart_eps(x_t=sample, t=t, v=pred_v)
                    sample = sample - (t - t_prev) * pred_v
                    del pred_v
                    continue
                out = self.sample_once(model, sample, t, t_prev, cond, **kwargs)
                sample = out.pred_x_prev
                if retain_history:
                    ret.pred_x_t.append(out.pred_x_prev)
                    ret.pred_x_0.append(out.pred_x_0)
                else:
                    del out"""
    return one(source,old,new)

PATCHES={
    "modules/sparse/spatial/spatial2channel.py":patch_spatial,
    "models/sc_vaes/sparse_unet_vae.py":patch_decoder,
    "modules/sparse/basic.py":patch_sparse,
    "modules/sparse/attention/modules.py":patch_attention,
    "models/structured_latent_flow.py":patch_flow,
    "pipelines/samplers/flow_euler.py":patch_sampler,
}

def apply(root):
    root=Path(root)
    changed={}
    for rel,fn in PATCHES.items():
        path=root/rel
        new=fn(path.read_text())
        compile(new,str(path),"exec")
        changed[path]=new
    # No writes until all anchors and syntax have passed.
    for path,new in changed.items(): path.write_text(new)
