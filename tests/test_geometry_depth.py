import shutil
import subprocess
import tempfile
import sys
import unittest
from pathlib import Path
import numpy as np
from runpod.geometry_depth import DepthRaster, projection, GeometryDepthTrace

@unittest.skipUnless(shutil.which("g++"), "CPU C++ compiler required")
class DepthTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name)/"libgeometry_depth.so"
        source = Path(__file__).resolve().parents[1]/"runpod"/"geometry_depth.cpp"
        subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC",str(source),"-o",str(path)],check=True)
        cls.raster = DepthRaster(path)

    @classmethod
    def tearDownClass(cls):
        if sys.platform == 'win32':
            import _ctypes
            _ctypes.FreeLibrary(cls.raster.lib._handle)
            del cls.raster
        cls.tmp.cleanup()

    def test_depth_nearest_and_winding(self):
        v = np.array([[0,0,3],[4,0,3],[0,4,3],[0,0,2],[4,0,2],[0,4,2]],np.float32)
        original = v.copy()
        f = np.array([[0,1,2],[5,4,3]],np.int32)
        matrix = np.column_stack([np.eye(3),np.zeros(3)])
        d = self.raster.depth(v,f,matrix,4,4)
        self.assertEqual(d[0,0],2)
        self.assertTrue(np.isinf(d[3,3]))
        np.testing.assert_array_equal(v,original)
        np.testing.assert_array_equal(d,self.raster.depth(v,f[::-1],matrix,4,4))

    def test_coordinate_transform(self):
        p = np.array([.1,.2,.3,1.])
        q = np.array([.1,.3,-.2,1.])
        np.testing.assert_allclose(projection("upstream")@p,projection("glb")@q)

    def test_invalid_face(self):
        v=np.zeros((3,3),np.float32)
        with self.assertRaises(ValueError):
            self.raster.depth(v,np.array([[0,1,3]]),np.column_stack([np.eye(3),np.zeros(3)]),4,4)

    def test_stage_artifacts(self):
        with tempfile.TemporaryDirectory() as root:
            trace=GeometryDepthTrace(root,self.raster)
            v=np.zeros((3,3),np.float32)
            f=np.array([[0,1,2]])
            out=trace.capture("after_initial_simplify",(v,f))
            self.assertEqual(out["label"],"03_initial_simplify")
            self.assertIsNone(trace.capture("after_initial_simplify",(v,f)))
            self.assertTrue((trace.directory/"03_initial_simplify.npz").is_file())
            self.assertTrue((trace.directory/"03_initial_simplify.json").is_file())
            self.assertTrue((trace.directory/"03_initial_simplify.png").is_file())


    def test_flat_runtime_default_library_and_capture(self):
        # Reproduce the Docker /app file layout and run in a fresh interpreter.
        # Prior tests passed because the library had lived outside the import path.
        source = Path(__file__).resolve().parents[1]/"runpod"/"geometry_depth.py"
        with tempfile.TemporaryDirectory() as root:
            shutil.copyfile(source, Path(root)/"geometry_depth.py")
            shutil.copyfile(Path(self.tmp.name)/"libgeometry_depth.so",
                            Path(root)/"libgeometry_depth.so")
            subprocess.run([sys.executable, "-c",
                            "import geometry_depth; "
                            "assert geometry_depth.__file__.endswith('geometry_depth.py'); "
                            "assert geometry_depth.smoke_test()"], cwd=root, check=True)
