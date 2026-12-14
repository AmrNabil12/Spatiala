import unittest
import sys
import numpy as np
from runpod.dc_ambiguity import (edge_key,edge_pairs,edge_evidence,quad_support,
    shared_face_corners,alternating,attribution_summary,native_with_state,field_attribution)
from runpod.cavity_test10 import identity
from runpod.cavity_test9 import identity as previous_identity


class CavityTest10Tests(unittest.TestCase):
    def test_shared_face_corners_all_axes(self):
        c=np.array([[[1,2,3],[2,2,3]],[[1,2,3],[1,3,3]],[[1,2,3],[1,2,4]]],np.int32)
        a,q=shared_face_corners(c)
        np.testing.assert_array_equal(a,[0,1,2])
        for i in range(3):
            self.assertTrue(np.all(q[i,:,i]==c[i,1,i]))
            self.assertEqual(len(np.unique(q[i],axis=0)),4)
            self.assertTrue(np.all(np.abs(q[i]-np.roll(q[i],1,axis=0)).sum(axis=1)==1))

    def test_reversed_and_diagonal_cells(self):
        c=np.array([[[2,2,3],[1,2,3]],[[1,2,3],[2,3,3]]],np.int32)
        a,q=shared_face_corners(c)
        np.testing.assert_array_equal(a,[0,-1])
        np.testing.assert_array_equal(q[0],[[2,2,3],[2,3,3],[2,3,4],[2,2,4]])

    def test_alternating_and_zero_signs(self):
        a=np.array([[-1,2,-3,4],[1,-2,3,-4],[-1,-1,1,1],[0,1,-1,1],[np.nan,1,-1,1]])
        np.testing.assert_array_equal(alternating(a),[1,1,0,0,0])

    def test_all_defective_edges_across_small_batches(self):
        f=np.array([[0,1,2],[1,0,3],[0,1,4],[1,0,5]],np.int32)
        r=edge_evidence(f,6,batch=2)
        np.testing.assert_array_equal(edge_pairs(r["keys"]),[[0,1]])
        np.testing.assert_array_equal(r["incidence"],[4])
        self.assertEqual(r["histogram"]["4"],1)

    def test_four_distinct_quads(self):
        q=np.array([[0,1,2,3],[1,0,4,5],[0,1,6,7],[1,0,8,9]],np.int32)
        f=q[:,[0,1,2,0,2,3]].reshape(-1,3)
        key=edge_key(np.array([0]),np.array([1]))
        t,n,m=quad_support(f,key,q,batch=2)
        self.assertEqual((int(t[0]),int(n[0]),int(m[0])),(4,4,0))

    def test_diagonal_in_one_quad(self):
        q=np.array([[0,1,2,3]],np.int32)
        f=q[:,[0,1,2,0,2,3]].reshape(-1,3)
        t,n,m=quad_support(f,edge_key(np.array([0]),np.array([2])),q,batch=2)
        self.assertEqual((int(t[0]),int(n[0]),int(m[0])),(2,1,1))

    def test_wrong_quad_table_rejected(self):
        f=np.array([[0,1,2],[0,2,3]],np.int32)
        with self.assertRaises(ValueError):
            quad_support(f,np.empty(0,np.uint64),np.array([[0,1,2,4]],np.int32))

    def test_empty_edge_support(self):
        q=np.array([[0,1,2,3]],np.int32)
        f=q[:,[0,1,2,0,2,3]].reshape(-1,3)
        r=edge_evidence(f,4,batch=3)
        self.assertEqual(len(r["keys"]),0)
        self.assertEqual(len(r["controls"]),1)
        self.assertTrue(all(len(x)==0 for x in quad_support(f,r["keys"],q,batch=2)))

    def test_attribution_requires_sign_and_quad_support(self):
        data=dict(axes=np.array([0,1,-1]),values=np.array([[-1,1,-1,1],[-1,1,-1,1],[np.nan]*4]))
        r=attribution_summary(data,np.array([4,4,4]),np.array([4,2,4]))
        self.assertEqual(r["strict_checkerboard"],2)
        self.assertEqual(r["checkerboard_four_distinct_quads"],1)

    def test_native_return_capture_restores_trace(self):
        def fake():
            coords=np.zeros((4,3),np.int32)
            unique_verts=np.arange(4)
            grid_verts=coords.copy()
            distances_vert=np.ones(4,np.float32)
            hashmap_vert=(np.zeros(1),np.zeros(1))
            quad_indices=np.array([[0,1,2,3]],np.int32)
            return coords,np.array([[0,1,2],[0,2,3]],np.int32)
        old=sys.gettrace()
        if old is not None:
            self.skipTest("An external tracer is active")
        result,state=native_with_state(fake)
        self.assertEqual(len(result[1]),2)
        self.assertEqual(len(state["coords"]),4)
        self.assertIsNone(sys.gettrace())

    def test_native_field_lookup_cpu(self):
        import torch
        coords=torch.tensor([[0,0,0],[1,0,0]],dtype=torch.int32)
        grid=torch.tensor([[1,0,0],[1,1,0],[1,1,1],[1,0,1]],dtype=torch.int32)
        state=dict(coords=coords,unique_verts=torch.arange(2),grid_verts=grid,
                   distances_vert=torch.tensor([-1.,2.,-3.,4.]),hashmap_vert=(None,None))
        def lookup(_,__,key,*dims):
            return torch.argmax((key[:,None,1:]==grid[None,:,:]).all(dim=2).int(),dim=1)
        data=field_attribution(np.array([[0,1]],np.int32),state,lookup,4,batch=1)
        np.testing.assert_array_equal(data["values"],[[-1,2,-3,4]])
        self.assertEqual(attribution_summary(data)["strict_checkerboard"],1)
        with self.assertRaises(ValueError):
            field_attribution(np.array([[0,1]],np.int32),state,
                              lambda a,b,key,*d:torch.zeros(len(key),dtype=torch.long),4)

    def test_distinct_identity(self):
        a=("a"*64,{},"source","b"*64)
        self.assertNotEqual(identity(*a),previous_identity(*a))


if __name__=="__main__":
    unittest.main()
