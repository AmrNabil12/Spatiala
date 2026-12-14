import unittest
import numpy as np
from runpod.dc_census import (quad_records,group_histogram_inplace,inventory,projected_storage,census_budget)
from runpod.dc_components import CORNERS,cell_components

class CavityTest22Tests(unittest.TestCase):
    def fixture(self):
        # Four cells surround a single x-directed edge. Field f=x-4.5.
        c=np.array([[4,4,4],[4,5,4],[4,5,5],[4,4,5]],np.int32)
        v=(c[:,None,0]+CORNERS[None,:,0]-4.5).astype(np.float32)
        l=cell_components(v)["labels"]
        return c,v,l,np.arange(4,dtype=np.int32)[None,:]
    def test_quad_crossing(self):
        c,v,l,q=self.fixture()
        s,a,e,lab,amb=quad_records(c,v,l,q)
        self.assertEqual(len(s),1)
        self.assertEqual(len(np.unique(a)),4)
        self.assertFalse(amb.any())
    def test_reversed_winding_same_keys(self):
        c,v,l,q=self.fixture()
        a=quad_records(c,v,l,q);b=quad_records(c,v,l,q[:,::-1])
        np.testing.assert_array_equal(a[0],b[0])
        np.testing.assert_array_equal(np.sort(a[1]),np.sort(b[1]))
    def test_noncyclic_rejected(self):
        c,v,l,q=self.fixture()
        with self.assertRaises(ValueError):quad_records(c,v,l,q[:,[0,2,1,3]])
    def test_inconsistent_field_rejected(self):
        c,v,l,q=self.fixture()
        v[0,6]=-2
        with self.assertRaises(ValueError):quad_records(c,v,l,q)
    def test_group_chunk_boundary(self):
        a=np.array([4,1,3,4,4,2,1,4,1,4,1],np.uint64)
        self.assertEqual(group_histogram_inplace(a,batch=2),{"4":1,"1":2,"5":1})
    def test_empty_groups(self):
        self.assertEqual(group_histogram_inplace(np.empty(0,np.uint64)),{})
    def test_partial_star_census(self):
        c,v,l,q=self.fixture()
        r=inventory(c,v,l,1,lambda a,b:q[a:b],batch=1)
        self.assertEqual(r["regular_arc_incidence"],{"1":4})
        self.assertEqual(r["referenced_component_vertices"],4)
        self.assertEqual(r["missing_crossings_in_referenced_components"],12)
        self.assertFalse(r["full_fan_combinatorial_preconditions"])
    def test_closed_single_corner_field(self):
        c=np.array([[x,y,z] for x in (4,5) for y in (4,5) for z in (4,5)],np.int32)
        v=np.where(np.all(c[:,None,:]+CORNERS==5,axis=2),-1.,1.).astype(np.float32)
        l=cell_components(v)["labels"]
        q=[]
        for axis in range(3):
            t=[a for a in range(3) if a!=axis]
            for side in (4,5):
                ring=[]
                for u,w in ((4,4),(5,4),(5,5),(4,5)):
                    p=np.empty(3,np.int32);p[axis]=side;p[t]=[u,w]
                    ring.append(int(np.flatnonzero(np.all(c==p,axis=1))[0]))
                q.append(ring)
        q=np.array(q,np.int32)
        r=inventory(c,v,l,len(q),lambda a,b:q[a:b],batch=2)
        self.assertEqual(r["regular_arc_incidence"],{"2":12})
        self.assertEqual(r["referenced_component_vertices"],8)
        self.assertEqual(r["missing_crossings_in_referenced_components"],0)
        self.assertTrue(r["full_fan_combinatorial_preconditions"])
        self.assertEqual(r["storage"]["explicit_fan"]["triangles"],48)
    def test_storage(self):
        r=projected_storage(10,20,12,40,4,3,6)
        self.assertEqual(r["explicit_fan"]["vertices"],72)
        self.assertEqual(r["explicit_fan"]["triangles"],160)
        self.assertEqual(r["selective_fan"]["triangles"],54)
    def test_budget_limit(self):
        with self.assertRaises(ValueError):census_budget(33_000_000,1)

if __name__=="__main__":unittest.main()
