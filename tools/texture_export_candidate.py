"""P30 exact raster accumulation and single CPU attribute conversion."""
import torch
import numpy as np
def composite(rast,mask,chunk):
    if (torch.is_grad_enabled() or type(rast) is not torch.Tensor or not rast.is_contiguous()
        or rast.shape!=chunk.shape or rast.dtype!=chunk.dtype or rast.device!=chunk.device
        or rast.untyped_storage().data_ptr()==chunk.untyped_storage().data_ptr()):
        return torch.where(mask,chunk,rast)
    return torch.where(mask,chunk,rast,out=rast)
def convert(attrs,layout):
    # Same NumPy FP32 multiply/clip/truncate as stock, same separate channel
    # arrays for the existing shared-donor UV padding implementation.
    host=attrs.cpu().numpy()
    return tuple(np.clip(host[...,layout[name]]*255,0,255).astype(np.uint8)
                 for name in ("base_color","metallic","roughness","alpha"))
def patch(src):
    a="        rast = torch.where(mask_chunk, rast_chunk, rast)"
    assert src.count(a)==1
    src=src.replace(a,'''        import os
        if os.getenv("SPATIALA_RASTER_REUSE_BUFFER")=="1":
            from texture_export_candidate import composite
            rast = composite(rast,mask_chunk,rast_chunk)
        else:
'''+ "    "+a,1)
    a="    base_color = np.clip(attrs[..., attr_layout['base_color']].cpu().numpy() * 255, 0, 255).astype(np.uint8)"
    b="    alpha = np.clip(attrs[..., attr_layout['alpha']].cpu().numpy() * 255, 0, 255).astype(np.uint8)"
    start=src.index(a);end=src.index(b,start)+len(b);old=src[start:end]
    assert old.count(".cpu().numpy()")==4
    new='''    import os
    if os.getenv("SPATIALA_BAKE_SINGLE_TRANSFER")=="1":
        from texture_export_candidate import convert
        base_color, metallic, roughness, alpha = convert(attrs,attr_layout)
    else:
'''+ "\n".join("    "+l for l in old.splitlines())
    src=src[:start]+new+src[end:]
    compile(src,"postprocess.py","exec");return src
