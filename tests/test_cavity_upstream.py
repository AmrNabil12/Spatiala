import unittest
import numpy as np
from runpod.cavity_upstream import (select, subset, replay_converter, subdivision_check,
                                    sparse_check, intersecting_faces)


class UpstreamTests(unittest.TestCase):
    def setUp(self):
        self.views=[(np.array([[8.,0.,0.,4.],[0.,8.,0.,4.],[0.,0.,1.,1.]]),
                     8,8,0.,2.)]

    def test_subset_identity_and_bounds(self):
        c=np.array([[0,1,1,1],[0,2,2,2]],np.int32)
        f=np.arange(16,dtype=np.float16).reshape(2,8)
        out=subset(c,4,self.views,logits=f)
        np.testing.assert_array_equal(out["coords"],c)
        np.testing.assert_array_equal(out["logits"],f)
        self.assertEqual(out["logits"].dtype,f.dtype)
        with self.assertRaises(ValueError):
            select(np.array([[0,4,0,0]]),4,self.views)

    def test_weighted_quad_and_missing_neighbor(self):
        c=np.array([[1,1,1],[1,1,2],[1,2,2],[1,2,1]],np.int32)
        d=dict(coords=c,dual_vertices=np.full((4,3),.5,np.float32),
               intersected_flag=np.array([[True,False,False]]+[[False]*3]*3),
               split_weight=np.array([[2],[1],[2],[1]],np.float32),grid=np.array(4))
        v,f,*_=replay_converter(d)
        np.testing.assert_array_equal(f,[[0,1,2],[0,2,3]])
        self.assertEqual(len(intersecting_faces(v,f,self.views[0])),2)
        for k in ("coords","dual_vertices","intersected_flag","split_weight"):
            d[k]=d[k][:-1]
        self.assertEqual(len(replay_converter(d)[1]),0)

    def test_subdivision_strict_sign(self):
        logits=np.array([[1,0,-1,1,-1,-1,-1,-1]],np.float32)
        d=dict(coords=np.array([[0,1,1,1]],np.int32),logits=logits,
               child_coords=np.array([[0,2,2,2],[0,3,3,2]],np.int32))
        self.assertEqual(subdivision_check(d,4,self.views)["missing"],0)
        self.assertEqual(subdivision_check(d,4,self.views)["unexpected"],0)

    def test_sparse_pool(self):
        x=np.full((1,1,4,4,4),-1.,np.float32)
        x[0,0,3,2,1]=1.
        c=np.array([[0,1,1,0]],np.int32)
        self.assertEqual(sparse_check(x,c,2)["missing"],0)
        self.assertEqual(sparse_check(x,c,2)["unexpected"],0)


if __name__=="__main__":
    unittest.main()
