"""Process-local receipt for an already hash-verified, freshly hydrated blob.
Existing/warm files are never trusted without a fresh hash. Full loaded-state
fingerprints remain mandatory. This is not a security boundary against a
privileged writer modifying files concurrently with loading.
"""
from pathlib import Path
import os
import threading

_lock=threading.Lock()
_receipts={}
def identity(path):
    p=Path(path).resolve(strict=True)
    st=p.stat()
    if not p.is_file():raise ValueError("not regular file")
    return str(p),(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)

def record_verified(path, info):
    try:
        key,stamp=identity(path)
        if stamp[2]!=info["bytes"]:return
        with _lock:_receipts[key]=(stamp,info["sha256"])
    except (OSError,ValueError):return

def has_receipt(path,size,sha):
    try:
        key,stamp=identity(path)
        with _lock:receipt=_receipts.get(key)
        return stamp[2]==size and receipt==(stamp,sha)
    except (OSError,ValueError):return False

def patch_hydration(src):
    old='                return info["bytes"]\n            finally:\n                temp.unlink(missing_ok=True)'
    new='            finally:\n                temp.unlink(missing_ok=True)\n            from verified_blob_receipt import record_verified\n            record_verified(dest,info)\n            return info["bytes"]'
    if src.count(old)!=1:raise ValueError("unexpected hydration code")
    out=src.replace(old,new,1);compile(out,"global_weights.py","exec");return out

def patch_loader(src):
    old='    if Path(model_file).stat().st_size!=size or file_sha(model_file)!=expected:'
    new='''    from verified_blob_receipt import has_receipt
    receipt = os.getenv("SPATIALA_WEIGHT_RECEIPT_REUSE") == "1" and has_receipt(model_file,size,expected)
    if receipt:
        LOG.info("P22 verified hydration receipt reused for %s",name)
    if Path(model_file).stat().st_size!=size or (not receipt and file_sha(model_file)!=expected):'''
    if src.count(old)!=1:raise ValueError("unexpected verified loader")
    out=src.replace(old,new,1);compile(out,"verified_weight_loader.py","exec");return out
