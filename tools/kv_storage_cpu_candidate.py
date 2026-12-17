"""P26: charge each retained tensor storage once within a bounded sampling cache."""
def patch(src):
    start=src.index("    size = result.numel() * result.element_size()")
    end=src.index("    return result",start)
    old=src[start:end]
    assert 'scope["bytes"] + size <= scope["limit"]' in old
    new='''    import os
    if os.getenv("SPATIALA_KV_UNIQUE_STORAGE") == "1":
        # The same conditioning tensor is referenced by many cache entries.
        # Count unique actual allocations, including the backing storage of views.
        # Keys are published only if the entry is retained, which also keeps
        # tensors alive and prevents storage identity reuse during this scope.
        seen=scope.setdefault("storage_keys",set())
        charges={}
        try:
            for t in (result,)+tuple(inputs):
                if type(t) is torch.Tensor:
                    storage=t.untyped_storage()
                    key=(str(t.device),storage._cdata)
                    if key not in seen:
                        charges[key]=storage.nbytes()
        except (AttributeError,RuntimeError):
            return result
        size=sum(charges.values())
        if scope["bytes"]+size<=scope["limit"]:
            scope["entries"][key if False else cache_key]=(inputs,result)
            scope["bytes"]+=size
            seen.update(charges)
    else:
'''.replace('scope["entries"][key if False else cache_key]','scope["entries"][cache_key]')+''.join("    "+line if line.strip() else line for line in old.splitlines(keepends=True))
    # Preserve the memo entry key while iterating storage identities.
    new=new.replace('    import os\n','    import os\n    cache_key=key\n',1).replace('key=(str(t.device),storage._cdata)','storage_key=(str(t.device),storage._cdata)').replace('if key not in seen:','if storage_key not in seen:').replace('charges[key]=storage.nbytes()','charges[storage_key]=storage.nbytes()')
    out=src[:start]+new+src[end:]
    compile(out,"inference_cpu_candidates.py","exec");return out
