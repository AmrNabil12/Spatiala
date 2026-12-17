"""Optional CPU exporter/IO candidates; not wired into the worker image."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

def inpaint_channels(base_color, metallic, roughness, alpha, mask_inv, workers=2):
    import cv2
    if workers not in (1,2,4):
        raise ValueError("workers must be 1, 2 or 4")
    channels=(base_color,metallic,roughness,alpha)
    radii=(3,1,1,1)
    def run(i):
        return cv2.inpaint(channels[i],mask_inv,radii[i],cv2.INPAINT_TELEA)
    if workers==1:
        result=tuple(run(i) for i in range(4))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result=tuple(pool.map(run,range(4)))
    return result[0],result[1][...,None],result[2][...,None],result[3][...,None]

def copy_checked_reuse(src,dst,expected=None):
    # Same streaming checksum and output bytes as global_weights.copy_checked.
    # Reuse one bounded allocation per copying thread.
    src,dst=Path(src),Path(dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256();count=0
    buf=bytearray(4*1024**2);view=memoryview(buf)
    with src.open("rb") as inp,dst.open("wb") as out:
        while True:
            n=inp.readinto(buf)
            if not n:break
            block=view[:n]
            out.write(block);h.update(block);count+=n
    info={"bytes":count,"sha256":h.hexdigest()}
    if expected is not None and info!=expected:
        dst.unlink(missing_ok=True)
        raise ValueError("Global cache blob checksum mismatch")
    return info

def patch_export(source):
    anchor="""    base_color = cv2.inpaint(base_color, mask_inv, 3, cv2.INPAINT_TELEA)
    metallic = cv2.inpaint(metallic, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    roughness = cv2.inpaint(roughness, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    alpha = cv2.inpaint(alpha, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]"""
    if source.count(anchor)!=1:
        raise ValueError("unexpected inpainting source")
    replacement="""    import os
    if os.getenv("SPATIALA_PARALLEL_INPAINT") == "1":
        from export_storage_cpu_candidates import inpaint_channels
        base_color, metallic, roughness, alpha = inpaint_channels(
            base_color, metallic, roughness, alpha, mask_inv,
            workers=int(os.getenv("SPATIALA_INPAINT_WORKERS", "2")))
    else:
"""+ "\n".join("    "+line for line in anchor.splitlines())
    result=source.replace(anchor,replacement,1)
    compile(result,"postprocess.py","exec")
    return result
