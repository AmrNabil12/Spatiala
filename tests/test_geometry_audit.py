import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from runpod.geometry_audit import topology,rasterize,compare_depth,session,CAMERAS
from runpod.geometry_quality import assess,enforce,GeometryQualityError
from runpod.geometry_audit_runtime import patch_pipeline,patch_export

ROOT=Path(__file__).resolve().parents[1]
V=np.array([[0,0,0],[.2,0,0],[0,.2,0],[0,0,.2]],dtype=np.float32)
F=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],dtype=np.int32)

class GeometryAuditTests(unittest.TestCase):
    def test_closed_and_open(self):
        s,_,_=topology(V,F,full=True)
        self.assertEqual(s["boundary_edges"],0)
        self.assertEqual(s["nonmanifold_edges"],0)
        self.assertEqual(s["inconsistent_winding_edges"],0)
        self.assertEqual(s["duplicate_faces"],0)
        self.assertEqual(s["connected_components"],1)
        s,_,_=topology(V,F[:-1],full=True)
        self.assertEqual(s["boundary_edges"],3)
        self.assertEqual(s["simple_loops"],1)
        self.assertEqual(s["branched_components"],0)
        self.assertGreater(s["boundary_perimeter"],0)

    def test_uv_weld_and_defects(self):
        f=np.arange(12,dtype=np.int32).reshape(-1,3)
        s,_,_=topology(V[F.ravel()],f,weld=True,full=True)
        self.assertEqual(s["boundary_edges"],0)
        self.assertEqual(s["welded_vertices"],4)
        s,_,_=topology(V,np.concatenate([F,F[:1]]),full=True)
        self.assertEqual(s["nonmanifold_edges"],3)
        self.assertEqual(s["duplicate_faces"],1)
        flipped=F.copy();flipped[0]=flipped[0,::-1]
        s,_,_=topology(V,flipped,full=True)
        self.assertEqual(s["inconsistent_winding_edges"],3)
        s,_,_=topology(V,np.array([[0,0,1]],dtype=np.int32),full=True)
        self.assertEqual(s["degenerate_faces"],1)
        s,_,_=topology(V,np.array([[0,1,99]],dtype=np.int32))
        self.assertEqual(s["invalid_faces"],1)

    def test_raster_missing_surface(self):
        if not (ROOT/"runpod/geometry_raster.so").exists():
            self.skipTest("build CPU raster first")
        triangle=np.array([[0,1,2]],dtype=np.int32)
        a=rasterize(V,triangle,128)
        b=rasterize(V,triangle[:0],128)
        self.assertGreater(np.isfinite(a["pos_z"]).sum(),0)
        self.assertEqual(np.isfinite(a["pos_z"]).sum(),np.isfinite(a["pos_z_front"]).sum())
        self.assertEqual(np.isfinite(a["neg_z_front"]).sum(),0)
        self.assertEqual(compare_depth(a,a)["pos_z"]["lost_hits"],0)
        self.assertGreater(compare_depth(a,b)["pos_z"]["lost_hits"],0)

    def test_empty_mesh(self):
        s,_,_=topology(V[:0],F[:0],full=True)
        self.assertEqual(s["faces"],0)
        self.assertEqual(s["boundary_edges"],0)

    def test_gate_requires_review_even_when_closed(self):
        stages={k:{} for k in ("A_raw","B_filled","C_initial_simplify","D_export_fill","F_final_simplify")}
        stages["G_glb"]=topology(V,F,full=True)[0]
        s=assess(stages)
        self.assertTrue(s["structural_pass"])
        self.assertFalse(s["quality_qualified"])
        with self.assertRaises(GeometryQualityError):enforce(s)
        stages["G_glb"]=topology(V,F[:-1],full=True)[0]
        self.assertFalse(assess(stages,require_closed=True)["structural_pass"])
        self.assertTrue(assess(stages)["structural_pass"])

    def test_audit_off_and_fail_closed_overlay(self):
        with patch.dict(os.environ,{"SPATIALA_GEOMETRY_AUDIT":"0","SPATIALA_GEOMETRY_GATE":"0"}):
            with tempfile.TemporaryDirectory() as d:
                with session(d,{},None) as a:self.assertIsNone(a)
                self.assertEqual(list(Path(d).iterdir()),[])
        pipeline=(ROOT/"trellis2/pipelines/trellis2_image_to_3d.py").read_text()
        exporter=(ROOT/"o-voxel/o_voxel/postprocess.py").read_text()
        compile(patch_pipeline(pipeline),"pipeline","exec")
        compile(patch_export(exporter),"exporter","exec")
        with self.assertRaises(ValueError):patch_export(exporter.replace("# --- UV Parameterization ---",""))
