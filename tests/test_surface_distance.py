import unittest
import numpy as np
from runpod.surface_distance import world_points,compare_visible_surfaces
from runpod.geometry_audit import CAMERAS


class SurfaceDistanceTests(unittest.TestCase):
    def test_inverse_camera_pixel_center(self):
        depth=np.full((4,4),-np.inf)
        depth[1,2]=.2
        mask=np.isfinite(depth)
        np.testing.assert_allclose(world_points(depth,mask,CAMERAS["pos_z"]),[[.15,.15,.2]])
        np.testing.assert_allclose(world_points(depth,mask,CAMERAS["pos_x"]),[[.2,.15,-.15]])

    def test_nearby_visibility_change_has_witness(self):
        a=np.full((64,64),-np.inf)
        b=a.copy()
        a[30:34,30:34]=.2
        b[30:34,31:35]=.2
        def unexpected(*args):
            raise AssertionError("Nearby visible points should supply all witnesses")
        r=compare_visible_surfaces({"pos_z":a},{"pos_z":b},{"pos_z":CAMERAS["pos_z"]},
            .01,source_distance=unexpected,candidate_distance=unexpected,max_voxels=2,max_fraction=0)
        self.assertTrue(r["pass"])

    def test_real_displacement_fails_in_both_directions(self):
        a=np.full((64,64),-np.inf)
        a[30:34,30:34]=.2
        b=a.copy()
        b[30:34,30:34]=.1
        calls=[]
        def far(p):
            calls.append(len(p))
            return np.full(len(p),.1)
        r=compare_visible_surfaces({"pos_z":a},{"pos_z":b},{"pos_z":CAMERAS["pos_z"]},
            .001,source_distance=far,candidate_distance=far,max_voxels=6,max_fraction=.005,max_region=24)
        self.assertFalse(r["pass"])
        self.assertEqual(calls,[16,16])
        self.assertEqual(r["views"]["pos_z"]["reference_to_candidate"]["unmatched"],16)
        self.assertEqual(r["views"]["pos_z"]["candidate_to_reference"]["unmatched"],16)

    def test_triangle_query_resolves_hidden_surface_but_not_one_way(self):
        a=np.full((64,64),-np.inf)
        a[30:34,30:34]=.2
        b=a.copy()
        b[30:34,30:34]=.1
        near=lambda p:np.full(len(p),.001)
        far=lambda p:np.full(len(p),.1)
        kw=dict(max_voxels=6,max_fraction=.005,max_region=24)
        args=({"pos_z":a},{"pos_z":b},{"pos_z":CAMERAS["pos_z"]},.001)
        self.assertTrue(compare_visible_surfaces(*args,source_distance=near,candidate_distance=near,**kw)["pass"])
        self.assertFalse(compare_visible_surfaces(*args,source_distance=near,candidate_distance=far,**kw)["pass"])
        with self.assertRaises(RuntimeError):
            compare_visible_surfaces(*args,source_distance=lambda p:np.full(len(p),np.nan),
                                     candidate_distance=near,**kw)


    def test_conservative_upper_bound_never_queries_or_claims_exact(self):
        a=np.full((64,64),-np.inf)
        b=a.copy()
        a[30:34,30:34]=.2
        b[30:34,30:34]=.1
        def unexpected(*args):
            raise AssertionError("Conservative test must not query")
        r=compare_visible_surfaces({"pos_z":a},{"pos_z":b},{"pos_z":CAMERAS["pos_z"]},
            .001,source_distance=unexpected,candidate_distance=unexpected,conservative_only=True)
        self.assertFalse(r["pass"])
        self.assertTrue(r["conservative_upper_bound"])
        self.assertEqual(r["views"]["pos_z"]["reference_to_candidate"]["unmatched"],16)
        self.assertEqual(r["views"]["pos_z"]["reference_to_candidate"]["triangle_queries"],0)

    def test_both_references_required_and_quarantine_only(self):
        from runpod.geometry_audit import progression_decision
        stats={"surface_guard":{"pass":False},"relative_to_remesh":{"pass":False},
               "distance_review":{"pass":True},"remesh_distance_review":{"pass":True}}
        self.assertFalse(progression_decision(stats)["pass"])
        self.assertTrue(progression_decision(stats,review_allowed=True)["pass"])
        stats["remesh_distance_review"]["pass"]=False
        self.assertFalse(progression_decision(stats,review_allowed=True)["pass"])
        stats["relative_to_remesh"]["pass"]=True
        self.assertTrue(progression_decision(stats,review_allowed=True)["pass"])
        self.assertFalse(stats["surface_guard"]["pass"])
