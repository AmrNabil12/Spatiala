import unittest
import numpy as np
from runpod.cavity_test7b import (face_topology, matched_maps, pixel_delta, identity,
    historical_gate, freeze_source, verify_source)
from runpod.cavity_test7 import identity as old_identity


class CavityTest7BTests(unittest.TestCase):
    def setUp(self):
        self.v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],np.float32)
        self.f=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]],np.int32)

    def test_tetrahedron_and_open_patch(self):
        closed=face_topology(self.v,self.f)
        self.assertEqual(closed["boundary_edges"],0)
        self.assertEqual(closed["nonmanifold_edges"],0)
        self.assertEqual(closed["winding_conflicts"],0)
        self.assertEqual(face_topology(self.v,self.f[:-1])["boundary_edges"],3)

    def test_duplicate_and_nonmanifold(self):
        result=face_topology(self.v,np.concatenate([self.f,self.f[:1]]))
        self.assertEqual(result["duplicate_index_faces"],1)
        self.assertEqual(result["nonmanifold_edges"],3)

    def test_orientation(self):
        f=self.f.copy()
        f[0]=f[0,::-1]
        self.assertEqual(face_topology(self.v,f)["winding_conflicts"],3)

    def test_zero_area(self):
        v=self.v.copy()
        v[2]=v[1]*.5
        self.assertGreaterEqual(face_topology(v,self.f)["zero_area_faces"],1)

    def test_depth_gate_both_layers(self):
        a=np.array([[1.,np.inf]],np.float32)
        b=np.array([[2.,np.inf]],np.float32)
        self.assertTrue(matched_maps((a,b),(a.copy(),b.copy()))["passed"])
        self.assertFalse(matched_maps((a,b),(a,b+.01))["passed"])

    def test_hit_losses_separate_from_motion(self):
        a=np.array([[1.,2.,np.inf]],np.float32)
        b=np.array([[1.1,np.inf,2.]],np.float32)
        result=pixel_delta(a,b,np.ones_like(a,bool))
        self.assertEqual((result["lost_hits"],result["gained_hits"],result["moved_over_tolerance"]),(1,1,1))

    def test_strict_raw_and_decoder_fill_gates(self):
        for stage in ("raw_baseline","decoder_fill"):
            self.assertFalse(historical_gate(dict(stage=stage,historical_passed=False)))
            self.assertFalse(historical_gate(dict(stage=stage)))
            self.assertTrue(historical_gate(dict(stage=stage,historical_passed=True)))

    def test_historical_native_mismatch_does_not_block_paired_replay(self):
        for stage in ("initial_simplify","pre_remesh","original_raw","original_final"):
            self.assertTrue(historical_gate(dict(stage=stage,historical_passed=False)))

    def test_source_freeze_and_mutation_rejected(self):
        pair=(self.v.copy(),self.f.copy())
        digest=freeze_source(pair)
        self.assertEqual(verify_source(pair,digest),digest)
        self.assertFalse(pair[0].flags.writeable)
        with self.assertRaises(ValueError):
            pair[0][0,0]=2
        pair[0].setflags(write=True)
        pair[0][0,0]=2
        pair[0].setflags(write=False)
        with self.assertRaises(ValueError):
            verify_source(pair,digest)

    def test_source_invalid_index_rejected(self):
        f=self.f.copy()
        f[0,0]=len(self.v)
        with self.assertRaises(ValueError):
            freeze_source((self.v.copy(),f))

    def test_distinct_request_from_test7(self):
        self.assertNotEqual(identity("a"*64,{},"a","b"*64),
                            old_identity("a"*64,{},"a","b"*64))

    def test_request_identity_binds_source(self):
        self.assertNotEqual(identity("a"*64,{},"a","b"*64),identity("a"*64,{},"b","b"*64))


if __name__=="__main__":
    unittest.main()
