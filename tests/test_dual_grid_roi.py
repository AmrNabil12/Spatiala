import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from runpod.dual_grid_roi import OFFSETS, reconstruct, canonical, compare_depth

class RoiReplayTests(unittest.TestCase):
    def fixture(self):
        c=np.array([10,10,10],np.int32)+OFFSETS[0]
        return dict(coords=c,dual_vertices=np.zeros((4,3),np.float32),
                    intersected_flag=np.array([[True,False,False]]+[[False]*3]*3),
                    split_weight=np.array([[2],[1],[2],[1]],np.float32),
                    grid_size=np.array([32]*3),voxel_size=np.full(3,1/32,np.float32),
                    aabb=np.array([[-.5]*3,[.5]*3],np.float32),
                    projection=np.zeros((3,4)),rectangle=np.array([-1,-1,1,1]),
                    halo_pixels=np.array(32))

    def test_upstream_weighted_split_and_tie(self):
        d=self.fixture()
        _,f,q=reconstruct(d)
        np.testing.assert_array_equal(f,[[0,1,2],[0,2,3]])
        self.assertTrue(q["complete"][0])
        d["split_weight"][:]=1
        _,f,_=reconstruct(d)
        np.testing.assert_array_equal(f,[[0,1,3],[3,1,2]])

    def test_missing_neighbor_drops_whole_quad(self):
        d=self.fixture()
        for k in ("coords","dual_vertices","intersected_flag","split_weight"):
            d[k]=d[k][:3]
        _,f,q=reconstruct(d)
        self.assertEqual(len(f),0)
        self.assertFalse(q["complete"][0])
        self.assertEqual(q["neighbor_local"][0,-1],-1)

    def test_duplicate_coords_rejected(self):
        d=self.fixture();d["coords"][1]=d["coords"][0]
        with self.assertRaises(ValueError):
            reconstruct(d)

    def test_winding_and_hits(self):
        a=np.array([[0,1,2],[4,5,6]])
        np.testing.assert_array_equal(canonical(a),canonical(a[::-1][:,[1,2,0]]))
        self.assertFalse(np.array_equal(canonical(a),canonical(a[:,::-1])))
        r=compare_depth(np.array([1.,np.inf]),np.array([1.,2.]),np.ones(2,bool))
        self.assertEqual(r["hit_mismatch"],1)

    @unittest.skipUnless(shutil.which("g++"),"CPU compiler required")
    def test_flat_runtime_end_to_end(self):
        source=Path(__file__).resolve().parents[1]/"runpod"
        with tempfile.TemporaryDirectory() as root:
            for name in ("geometry_depth.py","dual_grid_roi.py"):
                shutil.copyfile(source/name,Path(root)/name)
            subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC",
                            str(source/"geometry_depth.cpp"),"-o",str(Path(root)/"libgeometry_depth.so")],check=True)
            subprocess.run([sys.executable,"-c","import dual_grid_roi; assert dual_grid_roi.smoke_test()"],cwd=root,check=True)
