import unittest
import numpy as np
from runpod.cavity_test8 import audit_mesh, boundary_networks, screen, identity
from runpod.cavity_test7b import identity as previous_identity


class CavityTest8Tests(unittest.TestCase):
    def setUp(self):
        self.v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],np.float32)
        self.f=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]],np.int32)

    def test_closed_tetrahedron(self):
        r=audit_mesh(self.v,self.f)
        self.assertEqual(r["index"]["boundary_edges"],0)
        self.assertEqual(r["welded"]["nonmanifold_edges"],0)
        self.assertEqual(r["coincident_vertices"],0)

    def test_welding_detects_coincident_split(self):
        v=np.vstack([self.v,self.v[0]])
        f=self.f.copy()
        f[0,0]=4
        r=audit_mesh(v,f)
        self.assertEqual(r["coincident_vertices"],1)
        self.assertGreater(r["index"]["boundary_edges"],0)
        self.assertEqual(r["welded"]["boundary_edges"],0)

    def test_welded_duplicate_hidden_by_split(self):
        v=np.vstack([self.v,self.v[:3]])
        f=np.vstack([self.f,np.array([[4,6,5]],np.int32)])
        r=audit_mesh(v,f)
        self.assertEqual(r["index"]["duplicate_index_faces"],0)
        self.assertEqual(r["welded"]["duplicate_index_faces"],1)
        self.assertEqual(r["welded"]["nonmanifold_edges"],3)

    def test_single_boundary_cycle(self):
        r=boundary_networks(self.f[:-1])
        self.assertEqual((r["edges"],r["components"],r["degree2_components"]),(3,1,1))

    def test_branched_boundary_not_cycle(self):
        f=np.array([[0,1,2],[0,3,4]],np.int32)
        r=boundary_networks(f)
        self.assertEqual(r["components"],1)
        self.assertEqual(r["degree2_components"],0)
        self.assertEqual(r["irregular_vertices"],1)

    def test_two_disjoint_cycles(self):
        r=boundary_networks(np.array([[0,1,2],[3,4,5]],np.int32))
        self.assertEqual(r["degree2_components"],2)

    def test_identity_distinct_from_test7b(self):
        a=("a"*64,{},"source","b"*64)
        self.assertNotEqual(identity(*a),previous_identity(*a))

    def make_row(self,recess,nonmanifold=0):
        m=lambda role:dict(role=role,no_hit=0.,sensitivity=[dict(recessed=recess)]*3)
        topo={k:0 for k in ("boundary_edges","nonmanifold_edges","winding_conflicts","zero_area_faces","duplicate_index_faces")}
        welded=dict(topo,nonmanifold_edges=nonmanifold)
        return dict(topology_audit=dict(index=topo,welded=welded),views={"usb_banks":{
            "metrics":{"short_upper":m("interior"),"short_lower":m("interior"),"shell":m("housing")},
            "vs_unclean_first_hit":{"shell":dict(pixels=100,lost_hits=0,gained_hits=0,moved_over_tolerance=0)}}})

    def test_screen_requires_welded_topology(self):
        base=self.make_row(.5)
        orig=self.make_row(.3)
        self.assertTrue(screen(self.make_row(.5),base,orig)["passed"])
        self.assertFalse(screen(self.make_row(.5,1),base,orig)["passed"])

    def test_screen_rejects_recess_loss(self):
        self.assertFalse(screen(self.make_row(.46),self.make_row(.5),self.make_row(.3))["passed"])

    def test_screen_rejects_control_drift(self):
        candidate=self.make_row(.5)
        candidate["views"]["usb_banks"]["vs_unclean_first_hit"]["shell"]["moved_over_tolerance"]=3
        self.assertFalse(screen(candidate,self.make_row(.5),self.make_row(.3))["passed"])


if __name__=="__main__":
    unittest.main()
