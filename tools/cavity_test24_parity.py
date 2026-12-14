"""Local-only Test 24 parity against the already installed Test 23 prototype."""
import argparse
from pathlib import Path
import numpy as np
from runpod.dc_selective import assemble,audit
from tools.cavity_test12 import make_stars
from tools.cavity_test14 import ROOT,load_source,SOURCE_ATTEMPT
from tools.cavity_test17 import closed_fields
from tools.cavity_test23 import selective

def canonical(v,f):
    order=np.lexsort((v[:,2],v[:,1],v[:,0]))
    inv=np.empty(len(v),np.int32);inv[order]=np.arange(len(v),dtype=np.int32)
    tri=inv[f];k=tri.argmin(axis=1)
    tri=np.take_along_axis(tri,(k[:,None]+np.arange(3))%3,axis=1)
    return v[order],tri[np.lexsort((tri[:,2],tri[:,1],tri[:,0]))]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"output/cavity-test13"/(SOURCE_ATTEMPT+"-test13.zip"))
    args=parser.parse_args()
    for label,(s,d) in load_source(args.source).items():
        band=1. if label=="original" else .5
        data,target,ids,offsets=closed_fields(s,d)
        _,_,_,cr,_,_,_,_=make_stars(data)
        a,b,info=assemble(data["cells"],data["values"],data["labels"],cr.astype(np.int32),band,batch=257)
        v,f,old=selective(data,band,target)
        aa,bb=canonical(a,b);vv,ff=canonical(v,f)
        np.testing.assert_array_equal(aa,vv);np.testing.assert_array_equal(bb,ff)
        assert audit(a,b,info)["closed_edge_and_projection_gate"]
        print("Test 24 exact Test 23 parity",label,len(ids),"fixtures",len(a),"vertices",len(b),"faces",flush=True)
if __name__=="__main__":main()
