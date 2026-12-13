import unittest
import numpy as np
import torch

from runpod.cavity_depth import View
from runpod.cavity_test3 import exact, high_rng_state, suppression_mask, compare_regions


class CavityTest3Tests(unittest.TestCase):
    def test_cpu_rng_reconstructs_third_draw(self):
        g=torch.Generator().manual_seed(42)
        torch.randn((1,2,4,4,4),generator=g)
        torch.randn((19,8),generator=g)
        expected=torch.randn((23,8),generator=g)
        other=torch.Generator()
        other.set_state(high_rng_state(42,(1,2,4,4,4),(19,8)))
        self.assertTrue(torch.equal(expected,torch.randn((23,8),generator=other)))

    def test_exact_gate_checks_dtype_and_content(self):
        a=np.array([1.,2.],np.float32)
        self.assertTrue(exact(a,a.copy())["exact"])
        self.assertFalse(exact(a,a.astype(np.float64))["exact"])
        self.assertFalse(exact(a,a+.001)["exact"])

    def test_suppression_protects_rim_and_deep_faces(self):
        view=View.model_validate(dict(name="test",position=[0.,0.,1.],focal=[0.,0.,0.],
            up=[0.,1.,0.],full_size=32,parallel_scale=.5,crop=[0,0,32,32],
            near=.5,far=1.5,erode=1,regions=[
                dict(name="opening",role="interior",polygon=[[3,3],[28,3],[28,28],[3,28]],plane=[1.,0.,0.]),
                dict(name="rim",role="rim",polygon=[[16,16],[28,16],[28,28],[16,28]],plane=[1.,0.,0.])]))
        m=view.matrix("upstream")
        points=np.array([[8,8,1.],[10,8,1.],[8,10,1.],
                         [8,8,1.02],[10,8,1.02],[8,10,1.02],
                         [20,20,1.],[22,20,1.],[20,22,1.]])
        vertices=(points-m[:,3]) @ np.linalg.inv(m[:,:3]).T
        faces=np.arange(9).reshape(3,3)
        np.testing.assert_array_equal(suppression_mask(vertices,faces,view,.004),[True,False,False])

    def test_control_drift_and_no_hit_separate(self):
        a=dict(role="control",relative_p05_p50_p95=[0.,0.,0.],no_hit=0.,
               sensitivity=[dict(recessed=.1,shallow=.9)])
        b=dict(role="control",relative_p05_p50_p95=[0.,0.,0.],no_hit=.2,
               sensitivity=[dict(recessed=.1,shallow=.7)])
        result=compare_regions({"r":a},{"r":b},[.004])["r"]
        self.assertTrue(result["control_drift"])
        self.assertAlmostEqual(result["no_hit_delta"],.2)
        self.assertAlmostEqual(result["sensitivity"][0]["recessed_delta"],0.)


if __name__=="__main__":
    unittest.main()
