import unittest
from collections import Counter
import numpy as np
from runpod.edge_audit import full_index_audit, summarize_sorted_edges
from runpod.cavity_test9 import simplifier_schedule, audit_requirement, identity
from runpod.cavity_test8 import identity as previous_identity


class CavityTest9Tests(unittest.TestCase):
    def setUp(self):
        self.v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],np.float32)
        self.f=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]],np.int32)

    def test_tetrahedron_and_open_patch(self):
        r=full_index_audit(self.v,self.f,batch=2)
        self.assertEqual((r["unique_index_edges"],r["boundary_edges"],r["nonmanifold_edges"],r["winding_conflicts"]),(6,0,0,0))
        self.assertEqual(full_index_audit(self.v,self.f[:-1],batch=1)["boundary_edges"],3)

    def test_nonmanifold_and_winding(self):
        f=np.vstack([self.f,self.f[:1]])
        self.assertEqual(full_index_audit(self.v,f,batch=2)["nonmanifold_edges"],3)
        f=self.f.copy()
        f[0]=f[0,::-1]
        self.assertEqual(full_index_audit(self.v,f,batch=2)["winding_conflicts"],3)

    def test_repeated_and_zero_area(self):
        f=np.array([[0,0,1]],np.int32)
        r=full_index_audit(self.v,f,batch=1)
        self.assertEqual((r["repeated_index_faces"],r["zero_area_faces"]),(1,1))

    def test_invalid_face_rejected(self):
        with self.assertRaises(ValueError):
            full_index_audit(self.v,np.array([[0,1,9]],np.int32))

    def test_large_group_across_scan_boundary(self):
        codes=np.array([2,3]+[4]*30+[5]*31+[6,6,8],np.uint64)
        r=summarize_sorted_edges(codes,batch=3)
        self.assertEqual((r["unique_index_edges"],r["boundary_edges"],r["nonmanifold_edges"],r["winding_conflicts"],r["max_edge_incidence"]),(4,1,1,1,61))

    def test_random_exact_edge_counter(self):
        rng=np.random.default_rng(42)
        v=rng.random((30,3)).astype(np.float32)
        f=rng.integers(0,30,size=(111,3),dtype=np.int32)
        d=Counter(tuple(sorted((int(x),int(y)))) for a,b in [(0,1),(1,2),(2,0)] for x,y in f[:,[a,b]])
        for batch in (1,5,33,1024):
            r=full_index_audit(v,f,batch=batch)
            self.assertEqual((r["unique_index_edges"],r["boundary_edges"],r["nonmanifold_edges"]),
                (len(d),sum(x==1 for x in d.values()),sum(x>2 for x in d.values())))

    def test_schedule_threshold_and_checkpoints(self):
        class Fake:
            def __init__(self):
                self.results=iter([19_990_000,15_000_000,7_000_000,1_900_000])
                self.calls=[]
            def num_faces(self): return 20_000_000
            def simplify_step(self,*args):
                self.calls.append(args)
                return 100,next(self.results)
        native=Fake()
        seen=[]
        records=simplifier_schedule(native,lambda *a:seen.append(a))
        self.assertEqual(len(records),4)
        self.assertEqual([x[2] for x in native.calls],[1e-8,1e-7,1e-7,1e-7])
        self.assertEqual(seen[-1],(4,1_900_000,[4_000_000,2_000_000],True))
        self.assertEqual(len(seen),4)

    def test_schedule_noop(self):
        class Fake:
            def num_faces(self): return 1_000_000
        seen=[]
        self.assertEqual(simplifier_schedule(Fake(),lambda *a:seen.append(a)),[])
        self.assertEqual(seen,[(0,1_000_000,[],True)])

    def test_audit_limit(self):
        self.assertEqual(audit_requirement(22_000_000,45_000_000),24*45_000_000+12*22_000_000+1024**3)
        with self.assertRaises(ValueError):
            audit_requirement(1,60_000_001)

    def test_distinct_identity(self):
        a=("a"*64,{},"source","b"*64)
        self.assertNotEqual(identity(*a),previous_identity(*a))


if __name__=="__main__":
    unittest.main()
