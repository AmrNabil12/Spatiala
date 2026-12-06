"""Offline final GLB topology and fixed-view inspection. Never edits the GLB."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

if __package__:
    from .geometry_audit import Audit,CAMERAS,compare_depth
else:
    from geometry_audit import Audit,CAMERAS,compare_depth


def make_images(folder):
    folder=Path(folder)
    for path in sorted(folder.glob("*-depth.npz")):
        with np.load(path,allow_pickle=False) as data:
            for name in CAMERAS:
                depth,front=data[name],data[name+"_front"]
                hit=np.isfinite(depth)
                gray=np.zeros(depth.shape,np.uint8)
                gray[hit]=np.clip((depth[hit]+.6)/1.2*223+32,32,255).astype(np.uint8)
                image=np.repeat(gray[...,None],3,axis=2)
                # Red marks a nearest surface not visible with front-face culling.
                hidden=hit & (~np.isfinite(front) | (front<depth-1e-5))
                image[hidden]=[220,70,70]
                Image.fromarray(image).save(folder/(path.stem+"-"+name+".png"))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path,help="new output directory for --glb, or existing audit folder for images")
    p.add_argument("--glb",type=Path)
    p.add_argument("--reference",type=Path,help="reference G_glb-depth.npz, same camera and resolution")
    p.add_argument("--roi",nargs=5,metavar=("VIEW","X0","Y0","X1","Y1"),help="optional pixel ROI on the fixed depth images")
    a=p.parse_args()
    if a.glb:
        a.directory.mkdir(parents=True,exist_ok=False)
        audit=Audit(a.directory,{"source":str(a.glb),"offline":True})
        audit.glb(a.glb)
    make_images(a.directory)
    if a.reference:
        with np.load(a.reference,allow_pickle=False) as old,np.load(a.directory/"G_glb-depth.npz",allow_pickle=False) as new:
            if any(old[k].shape!=new[k].shape for k in CAMERAS):
                raise ValueError("Reference camera image size differs")
            result={"full_views":compare_depth(old,new)}
            if a.roi:
                view,*bounds=a.roi
                if view not in CAMERAS:raise ValueError("Unknown camera")
                x0,y0,x1,y1=map(int,bounds)
                h,w=old[view].shape
                if not(0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError("Invalid ROI")
                region=lambda d:{k:d[k][y0:y1,x0:x1] for k in CAMERAS}
                result["roi"]={"view":view,"bounds":[x0,y0,x1,y1],
                               "metrics":compare_depth(region(old),region(new))[view]}
            (a.directory/"reference-comparison.json").write_text(json.dumps(result,indent=2))
    print("Inspection complete; semantic review remains required.")


if __name__=="__main__":
    main()
