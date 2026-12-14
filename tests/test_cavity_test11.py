import unittest
import numpy as np
from runpod.dc_components import (CORNERS,FACE_CORNERS,FACE_EDGES,EDGE_CORNERS,
    cell_components,determinant,unique_cells,classify_arcs,native_cell_values)
from runpod.cavity_test11 import identity
from runpod.cavity_test10 import identity as previous_identity


class CavityTest11Tests(unittest.TestCase):
    def test_all_256_sign_cases(self):
        v=np.array([[(-1 if i&(1<<j) else 1) for j in range(8)]
                    for i in range(256)],np.float32)
        for tie in (True,False):
            r=cell_components(v,batch=17,tie_positive=tie)
            cross=(v[:,EDGE_CORNERS[:,0]]<0)!=(v[:,EDGE_CORNERS[:,1]]<0)
            np.testing.assert_array_equal(r["labels"]>=0,cross)
            self.assertEqual(int(r["components"][0]),0)
            self.assertEqual(int(r["components"][-1]),0)
            self.assertTrue(np.all(r["components"][1:-1]>=1))
            self.assertLessEqual(int(r["components"].max()),4)

    def test_single_corner_component(self):
        v=np.ones((1,8),np.float32)
        v[0,0]=-1
        r=cell_components(v)
        self.assertEqual(int(r["components"][0]),1)
        self.assertEqual(int(np.sum(r["labels"]>=0)),3)

    def test_plane_component(self):
        v=np.where(CORNERS[:,0]==0,-1.,1.).astype(np.float32)[None,:]
        r=cell_components(v)
        self.assertEqual(int(r["components"][0]),1)
        self.assertEqual(int(np.sum(r["labels"]>=0)),4)

    def test_determinant(self):
        np.testing.assert_array_equal(determinant(np.array([[2,-1,2,-1],[1,-2,1,-2],[1,-1,1,-1]])),[3,-3,0])

    def test_two_disconnected_corners(self):
        v=np.ones((1,8),np.float32)
        v[0,[0,7]]=-1
        self.assertEqual(int(cell_components(v)["components"][0]),2)

    def test_zero_corner_flag(self):
        v=np.ones((1,8),np.float32)
        v[0,0]=0
        self.assertTrue(cell_components(v)["zero_corner"][0])

    def test_common_face_orientation(self):
        for a in range(3):
            off=np.zeros(3,np.int32);off[a]=1
            np.testing.assert_array_equal(CORNERS[FACE_CORNERS[2*a+1]],
                                          CORNERS[FACE_CORNERS[2*a]]+off)

    def fixture(self):
        cells=np.array([[0,0,0],[1,0,0]],np.int32)
        data=dict(cells=cells[None,:,:],axes=np.array([0],np.int8),
                  values=np.array([[2,-1,2,-1]],np.float32))
        v=np.ones((2,8),np.float32)*3
        v[0,FACE_CORNERS[1]]=data["values"][0]
        v[1,FACE_CORNERS[0]]=data["values"][0]
        return data,cells,np.array([[0,1]],np.int32),v

    def test_two_arc_split(self):
        d,c,r,v=self.fixture()
        g=cell_components(v)
        a=classify_arcs(d,c,r,v,g)
        self.assertEqual(int(a["classification"][0]),2)

    def test_parallel_edge_detection(self):
        d,c,r,v=self.fixture()
        g=cell_components(v)
        # Construct the aliased endpoint assignment as an explicit negative control.
        g["labels"][:]=np.where(g["labels"]>=0,0,-1)
        a=classify_arcs(d,c,r,v,g)
        self.assertEqual(int(a["classification"][0]),0)

    def test_mismatched_shared_face_rejected(self):
        d,c,r,v=self.fixture()
        v[0,FACE_CORNERS[1][0]]=4
        with self.assertRaises(ValueError):
            classify_arcs(d,c,r,v,cell_components(v))

    def test_unique_cells_reconstruct_pair(self):
        d,c,r,v=self.fixture()
        d["cells"]=np.concatenate([d["cells"],d["cells"][:,::-1]],axis=0)
        q,ids=unique_cells(d)
        np.testing.assert_array_equal(q[ids],d["cells"])

    def test_native_corner_lookup(self):
        import torch
        grid=torch.as_tensor(CORNERS,dtype=torch.int32)
        field=torch.arange(8,dtype=torch.float32)
        state=dict(grid_verts=grid,distances_vert=field,hashmap_vert=(None,None))
        def lookup(_,__,key,*dims):
            return torch.argmax((key[:,None,1:]==grid[None,:,:]).all(dim=2).int(),dim=1)
        x=native_cell_values(np.zeros((1,3),np.int32),state,lookup,4,batch=1)
        np.testing.assert_array_equal(x,np.arange(8,dtype=np.float32)[None,:])

    def test_distinct_identity(self):
        a=("a"*64,{},"source","b"*64)
        self.assertNotEqual(identity(*a),previous_identity(*a))


if __name__=="__main__":
    unittest.main()
