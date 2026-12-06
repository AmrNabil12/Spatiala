import os
import unittest
from unittest.mock import patch
import numpy as np
import torch

from runpod.geometry_guard import capped_simplify, exact_cleanup, surface_metrics, enabled
from runpod.geometry_memory import weighted_faces
from runpod.geometry_quality import GeometryQualityError
from test_mesh_workspace import CpuHash


class Native:
    def __init__(self, reductions):
        self.num_faces=100
        self.cu_mesh=self
        self.reductions=iter(reductions)
        self.costs=[]
    def simplify_step(self,edge,skinny,threshold,timing):
        self.costs.append(threshold)
        self.num_faces-=next(self.reductions,0)
        return 10,self.num_faces


class QualityGuardTests(unittest.TestCase):
    def test_cost_bounded(self):
        m=Native([0,0,0,0,0,0,0,0])
        r=capped_simplify(m,50,cost_start=1e-9,cost_max=4e-9,guard=lambda:None)
        self.assertFalse(r["target_reached"])
        self.assertEqual(max(m.costs),4e-9)
        self.assertLess(len(m.costs),10)
        m=Native([25,25])
        r=capped_simplify(m,50,guard=lambda:None)
        self.assertTrue(r["target_reached"])
        self.assertEqual(r["actual_faces"],50)

    def test_surface_guard_catches_local_defect(self):
        a=np.full((64,64),.25,dtype=np.float32)
        b=a.copy()
        b[10:16,10:16]=.1
        self.assertFalse(surface_metrics({"z":a},{"z":b},1/1408)["pass"])
        b=a.copy()
        b[10,10]-=.001
        self.assertTrue(surface_metrics({"z":a},{"z":b},1/1408)["pass"])
        b=a.copy()
        b[10:16,10:16]=-np.inf
        self.assertFalse(surface_metrics({"z":a},{"z":b},1/1408)["pass"])
        b=a.copy()
        b[10:16,10:16]=.4
        self.assertFalse(surface_metrics({"z":a},{"z":b},1/1408)["pass"])

    def test_exact_cleanup_keeps_nonredundant_thin_faces(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,0],[0,1e-12,0],[.5,0,0]],dtype=np.float32)
        f=np.array([[0,1,2],[3,2,1],[0,1,5],[0,1,4]],dtype=np.int32)
        vv,ff,r=exact_cleanup(v,f)
        self.assertEqual(len(ff),2)
        self.assertEqual(r["removed_duplicate"],1)
        self.assertEqual(r["removed_degenerate"],1)
        self.assertEqual(r["exact_welded_vertices"],1)
        self.assertTrue(np.any(vv[:,1]==np.float32(1e-12)))
        with self.assertRaises(GeometryQualityError):
            exact_cleanup(v,np.array([[0,1,99]],np.int32))

    def test_hash_identity_and_corner_check(self):
        coords=torch.cartesian_prod(*[torch.arange(3,dtype=torch.int32)]*3)
        table=CpuHash()
        keys=torch.cat((torch.zeros_like(coords[:,:1]),coords),dim=1)
        table.hashmap_insert_3d_idx_as_val_cuda(None,None,keys,3,3,3)
        flags=torch.ones((len(coords),3),dtype=torch.bool)
        weights=torch.ones((len(coords),1))
        offsets=torch.tensor([[[[0,0,0],[0,0,1],[0,1,1],[0,1,0]],
                               [[0,0,0],[1,0,0],[1,0,1],[0,0,1]],
                               [[0,0,0],[0,1,0],[1,1,0],[1,0,0]]]],dtype=torch.int32)
        s1=torch.tensor([0,1,2,0,2,3])
        s2=torch.tensor([0,1,3,3,1,2])
        args=(coords,flags,weights,offsets,s1,s2,(None,None))
        with patch.dict(os.environ,{"SPATIALA_GEOMETRY_PRESERVE":"0"}):
            baseline=weighted_faces(*args,table.hashmap_lookup_3d_cuda,[3]*3,chunk=4)
        with patch.dict(os.environ,{"SPATIALA_GEOMETRY_PRESERVE":"1"}):
            actual=weighted_faces(*args,table.hashmap_lookup_3d_cuda,[3]*3,chunk=4)
            self.assertTrue(torch.equal(actual,baseline))
            def broken(*args):
                return torch.zeros_like(table.hashmap_lookup_3d_cuda(*args))
            with self.assertRaisesRegex(ValueError,"hash identity"):
                weighted_faces(*args,broken,[3]*3,chunk=4)
