import unittest
import numpy as np
from runpod.dc_selective import assemble,audit,exact_coincidences,canonical_ring
from runpod.dc_components import CORNERS,EDGE_CORNERS,cell_components

def fixture(negative):
    cells=np.array([[x,y,z] for x in range(1,6) for y in range(1,6) for z in range(1,6)],np.int32)
    p=cells[:,None,:]+CORNERS
    v=np.ones(p.shape[:2],np.float32)
    for xyz,value in negative:
        v[np.all(p==xyz,axis=2)]=value
    mask=(v<0).any(axis=1)&(v>0).any(axis=1)
    cells=cells[mask];v=v[mask];g=cell_components(v)
    groups={}
    for i,c in enumerate(cells):
        for e,(lo,hi) in enumerate(EDGE_CORNERS):
            if (v[i,lo]<0)==(v[i,hi]<0):continue
            axis=e//4;origin=c+CORNERS[lo];off=origin-c
            u,w=off[(axis+1)%3],off[(axis+2)%3];slot=int(u if w==0 else 3-u)
            groups.setdefault((tuple(origin),axis),{})[slot]=i
    assert all(len(s)==4 for s in groups.values())
    q=np.array([[s[k] for k in range(4)] for s in groups.values()],np.int32)
    return cells,v,g["labels"],q

class TestSelective24(unittest.TestCase):
    def single(self):return fixture([((3,3,3),-1.)])
    def checker(self):return fixture([((3,3,3),-2.),((3,4,4),-2.)])
    def test_closed_single(self):
        v,f,r=assemble(*self.single(),batch=2)
        self.assertEqual((len(v),len(f)),(8,12))
        self.assertTrue(audit(v,f,r)["closed_edge_and_projection_gate"])
    def test_checkerboard(self):
        v,f,r=assemble(*self.checker(),batch=2)
        self.assertGreater(r["census"]["ambiguous_arcs"],0)
        self.assertEqual(len(f),r["census"]["storage"]["selective_fan"]["triangles"])
        self.assertTrue(audit(v,f,r)["closed_edge_and_projection_gate"])
    def test_reversed_native_ring(self):
        c,a,l,q=self.checker()
        x=assemble(c,a,l,q,batch=3);y=assemble(c,a,l,q[:,::-1],batch=3)
        np.testing.assert_array_equal(x[0],y[0]);np.testing.assert_array_equal(x[1],y[1])
    def test_partial_rejected(self):
        c,a,l,q=self.single()
        with self.assertRaises(ValueError):assemble(c,a,l,q[:-1],batch=2)
    def test_zero_corner_rejected(self):
        c,a,l,q=self.single()
        a[a<0]=0
        with self.assertRaises(ValueError):assemble(c,a,l,q,batch=2)
    def test_coincidences(self):
        n,p=exact_coincidences(np.array([[0,1,2],[0,1,3],[0,1,2],[0,1,2]],np.float32),batch=1)
        self.assertEqual(n,2)
    def test_budget(self):
        with self.assertRaises(ValueError):assemble(*self.single(),headroom=lambda:0)

if __name__=="__main__":unittest.main()
