"""Reproducible CPU validation; optional accepted GLB not needed or uploaded."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
import cv2
import numpy as np
from export_storage_cpu_candidates import inpaint_channels,copy_checked_reuse,patch_export

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runpod"))
from global_weights import copy_checked

def measure(fn):
    ts=[]
    for _ in range(3):
        t=time.perf_counter();fn();ts.append(time.perf_counter()-t)
    return statistics.median(ts)

def paint():
    patch_export((ROOT/"o-voxel/o_voxel/postprocess.py").read_text())
    rng=np.random.default_rng(42)
    for size in (512,2048):
        channels=(rng.integers(0,256,(size,size,3),dtype=np.uint8),)+tuple(
            rng.integers(0,256,(size,size,1),dtype=np.uint8) for _ in range(3))
        y,x=np.ogrid[:size,:size]
        masks=[((x%71<2)|(y%83<2)).astype(np.uint8),
            ((x%33<3)|(y%37<3)|(((x%128-64)**2+(y%128-64)**2)<14**2)).astype(np.uint8)]
        for mask in masks:
            stock=(cv2.inpaint(channels[0],mask,3,cv2.INPAINT_TELEA),)+tuple(
                cv2.inpaint(c,mask,1,cv2.INPAINT_TELEA)[...,None] for c in channels[1:])
            for workers in (1,2,4):
                for _ in range(2):
                    out=inpaint_channels(*channels,mask,workers)
                    assert all(a.shape==b.shape and a.dtype==b.dtype and np.array_equal(a,b) for a,b in zip(stock,out))
            if size==2048:
                times={w:measure(lambda:inpaint_channels(*channels,mask,w)) for w in (1,2,4)}
                print("EXPORT_RESULT "+json.dumps({"size":size,"coverage":float(mask.mean()),"seconds":times,"exact":True}),flush=True)

def io_test():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        for size in (0,1,4*1024**2-1,4*1024**2,4*1024**2+123,32*1024**2+7):
            src=p/"source";src.write_bytes(os.urandom(size))
            expected=copy_checked(src,p/"stock")
            assert copy_checked_reuse(src,p/"candidate",expected)==expected
            assert (p/"stock").read_bytes()==(p/"candidate").read_bytes()
            wrong=dict(expected,sha256="0"*64)
            try:copy_checked_reuse(src,p/"bad",wrong)
            except ValueError:assert not (p/"bad").exists()
            else:raise AssertionError("checksum mismatch was accepted")
        print("STORAGE_RESULT "+json.dumps({"cases":6,"exact":True,"mismatch_removed":True}),flush=True)
if __name__=="__main__":paint();io_test()
