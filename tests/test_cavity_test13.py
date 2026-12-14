import unittest
import numpy as np
from runpod.dc_neighborhoods import (complete_neighborhood,verify_stars,face_corners,select_targets,
    risk_faces,verify_active_cells,xyz_key,native_with_cells)
from runpod.dc_components import CORNERS,cell_components,classify_arcs
from runpod.cavity_test13 import identity
from runpod.cavity_test11 import identity as previous_identity


class CavityTest13Tests(unittest.TestCase):
    def fixture(self):
        c=np.array([[[4,4,4],[5,4,4]]],np.int32)
        d=dict(cells=c,axes=np.array([0],np.int8),values=np.array([[2,-1,2,-1]],np.float32))
        cells,p,a=complete_neighborhood(d,16)
        q=cells[:,None,:]+CORNERS
        values=np.ones(q.shape[:2],np.float32)*3
        for corner,value in zip(face_corners(d)[0],d["values"][0]):
            values[np.all(q==corner,axis=-1)]=value
        return d,cells,p,a,values

    def test_exact_four_star_closure(self):
        d,c,p,a,v=self.fixture()
        self.assertEqual(len(c),10)
        self.assertEqual(len(p),4)
        self.assertEqual(verify_stars(c,v,p,a),4)

    def test_missing_neighbor_rejected(self):
        d,c,p,a,v=self.fixture()
        with self.assertRaises(ValueError):
            verify_stars(c[1:],v[1:],p,a)

    def test_inconsistent_crossing_rejected(self):
        d,c,p,a,v=self.fixture()
        q=c[:,None,:]+CORNERS
        hit=np.argwhere(np.all(q==face_corners(d)[0,1],axis=2))
        v[tuple(hit[0])]=-2
        with self.assertRaises(ValueError):
            verify_stars(c,v,p,a)

    def test_reversed_face_identity(self):
        d,c,p,a,v=self.fixture()
        d["cells"]=d["cells"][:,::-1]
        q,x,y=complete_neighborhood(d,16)
        np.testing.assert_array_equal(q,c)
        np.testing.assert_array_equal(x,p)
        np.testing.assert_array_equal(y,a)

    def test_neighbor_bounds(self):
        d,c,p,a,v=self.fixture()
        d["cells"]-=np.array([0,4,4],np.int32)
        with self.assertRaises(ValueError):
            complete_neighborhood(d,16)

    def test_deterministic_selection_keeps_mandatory(self):
        c=np.zeros((8,2,3),np.int32)
        c[:,:,0]=np.arange(8)[:,None]+4
        c[:,1,0]+=1
        d=dict(cells=c,axes=np.zeros(8,np.int8))
        r=np.tile(np.array([[0,1]],np.int32),(8,1))
        g=dict(singular_faces=np.zeros(2,np.int8))
        result=dict(classification=np.array([0,0,1,1,1,2,2,2]),determinant=np.ones(8))
        risk=np.array([0,0,0,1,0,0,1,0],bool)
        ix,reason=select_targets(d,g,r,result,risk,.5,sample=1)
        self.assertEqual(set(ix),{0,1,2,3,5,6})
        self.assertEqual(int(reason[np.where(ix==3)[0][0]]&4),4)
        self.assertEqual(len(select_targets(d,g,r,result,risk,1.,sample=1)[0]),8)

    def test_selection_order_independent_of_native_rows(self):
        c=np.zeros((9,2,3),np.int32)
        c[:,:,0]=np.arange(9)[:,None]+5
        c[:,1,0]+=1
        d=dict(cells=c,axes=np.zeros(9,np.int8))
        r=np.tile(np.array([[0,1]],np.int32),(9,1))
        g=dict(singular_faces=np.zeros(2,np.int8))
        result=dict(classification=np.full(9,2),determinant=np.ones(9))
        risk=np.zeros(9,bool)
        a,_=select_targets(d,g,r,result,risk,.5,sample=3)
        p=np.array([8,3,1,7,5,4,0,2,6])
        b,_=select_targets({k:v[p] for k,v in d.items()},g,r[p],
                           {k:v[p] for k,v in result.items()},risk[p],.5,sample=3)
        np.testing.assert_array_equal(a,p[b])

    def test_risk_probe_regular_separation(self):
        d,c,p,a,v=self.fixture()
        g=cell_components(v)
        r=np.searchsorted(xyz_key(c),xyz_key(d["cells"])).astype(np.int32)
        result=classify_arcs(d,c,r,v,g)
        self.assertFalse(risk_faces(d,c,r,v,g,result,.5,batch=1)[0])

    def test_active_cell_lookup(self):
        import torch
        d,c,p,a,v=self.fixture()
        grid=torch.as_tensor(c,dtype=torch.int32)
        state=dict(coords=grid,hashmap_vox=(None,None))
        def lookup(_,__,key,*dims):
            return torch.argmax((key[:,None,1:]==grid[None,:,:]).all(dim=2).int(),dim=1)
        verify_active_cells(c,state,lookup,16,batch=3)
        with self.assertRaises(ValueError):
            verify_active_cells(c,state,lambda a,b,key,*d:torch.zeros(len(key),dtype=torch.long),16)

    def test_distinct_identity(self):
        a=("a"*64,{},"source","b"*64)
        self.assertNotEqual(identity(*a),previous_identity(*a))


if __name__=="__main__":
    unittest.main()
