import unittest
import torch
from runpod.direct_remesh import refine_level,corner_distances,assemble,split_quads,project
from test_mesh_workspace import CpuHash


class FakeBVH:
    def __init__(self):
        self.rows=[]
    def unsigned_distance(self,p,return_uvw=False):
        self.rows.append(len(p))
        return p.norm(dim=1),torch.zeros(len(p),dtype=torch.long),torch.tensor([1.,0.,0.]).expand(len(p),3) if return_uvw else None


class DirectRemeshTests(unittest.TestCase):
    def test_refine_preserves_order_and_queries(self):
        coords=torch.cartesian_prod(*[torch.arange(4,dtype=torch.int32)]*3)
        offsets=torch.tensor([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,1],[1,0,1],[0,1,1],[1,1,1]],dtype=torch.int32)
        center=torch.zeros(3)
        bvh=FakeBVH()
        for expand,res in [(False,4),(True,8)]:
            candidates=(coords[:,None,:]*2+offsets).reshape(-1,3) if expand else coords
            expected=candidates[(((candidates.float()+.5)/res-.5).norm(dim=1)-.2).abs()<.87/res]
            actual=refine_level(coords,offsets,bvh,center,1.,res,.2,expand,chunk=32)
            self.assertTrue(torch.equal(actual,expected))
        self.assertLessEqual(max(bvh.rows),32)
        torch.testing.assert_close(corner_distances(coords,bvh,center,1.,4,.2,chunk=5),(coords.float()/4-.5).norm(dim=1)-.2)

    def test_assembly_matches_full_reference(self):
        coords=torch.cartesian_prod(*[torch.arange(4,dtype=torch.int32)]*3)
        torch.manual_seed(9)
        dual=coords.float()+torch.rand(len(coords),3)*.1
        signs=torch.randint(-1,2,(len(coords),3),dtype=torch.int32)
        offsets=torch.tensor([[[[0,0,0],[0,0,1],[0,1,1],[0,1,0]],
            [[0,0,0],[1,0,0],[1,0,1],[0,0,1]],[[0,0,0],[0,1,0],[1,1,0],[1,0,0]]]],dtype=torch.int32)
        tables=tuple(torch.tensor(x) for x in ([0,1,2,0,2,3],[0,2,1,0,3,2],[0,1,3,3,1,2],[0,3,1,3,2,1]))
        h=CpuHash()
        keys=torch.cat((torch.zeros_like(coords[:,:1]),coords),1)
        h.hashmap_insert_3d_idx_as_val_cuda(None,None,keys,4,4,4)
        mask=signs!=0
        neigh=(coords[:,None,None,:]+offsets)[mask]
        keys=torch.cat((torch.zeros_like(neigh.reshape(-1,3)[:,:1]),neigh.reshape(-1,3)),1)
        idx=h.hashmap_lookup_3d_cuda(None,None,keys,4,4,4).reshape(-1,4).int()
        valid=(idx!=-1).all(1)
        idx=idx[valid]
        unique=torch.unique(idx)
        mapping=torch.zeros(len(coords),dtype=torch.int32)
        mapping[unique]=torch.arange(len(unique),dtype=torch.int32)
        expected_v=dual[unique]/4-.5
        expected_f=split_quads(expected_v,mapping[idx],signs[mask][valid],tables)
        for chunk in (1,7,23,1000):
            v,f=assemble(coords,dual,signs,offsets,tables,(None,None),h.hashmap_lookup_3d_cuda,4,1.,torch.zeros(3),chunk)
            self.assertTrue(torch.equal(v,expected_v))
            self.assertTrue(torch.equal(f,expected_f))

    def test_project_uses_original_face_ids(self):
        v=torch.rand(31,3)
        orig=torch.tensor([[.1,.2,.3],[0.,0.,0.],[1.,0.,0.]])
        f=torch.tensor([[0,1,2]],dtype=torch.int32)
        expected=v-.7*(v-orig[0])
        bvh=FakeBVH()
        torch.testing.assert_close(project(v,orig,f,bvh,.7,chunk=4),expected,rtol=0,atol=0)
        self.assertLessEqual(max(bvh.rows),4)


    def test_dual_edge_localization_matches_face_incidence(self):
        from runpod.geometry_memory import localize_edges
        import os
        from unittest.mock import patch
        coords=torch.cartesian_prod(*[torch.arange(4,dtype=torch.int32)]*3)
        table=CpuHash()
        keys=torch.cat([torch.zeros_like(coords[:,:1]),coords],dim=1)
        table.hashmap_insert_3d_idx_as_val_cuda(None,None,keys,4,4,4)
        offsets=torch.tensor([[[[0,0,0],[0,0,1],[0,1,1],[0,1,0]],
            [[0,0,0],[1,0,0],[1,0,1],[0,0,1]],[[0,0,0],[0,1,0],[1,1,0],[1,0,0]]]],dtype=torch.int32)
        torch.manual_seed(7)
        all_neigh=coords[:,None,None,:]+offsets
        flags=(torch.rand(len(coords),3)>.15)&(all_neigh<4).all(3).all(2)
        neigh=all_neigh[flags]
        keys=torch.cat([torch.zeros_like(neigh.reshape(-1,3)[:,:1]),neigh.reshape(-1,3)],dim=1)
        q=table.hashmap_lookup_3d_cuda(None,None,keys,4,4,4).long().reshape(-1,4)
        edges=torch.cat([q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]]])
        _,counts=torch.unique(edges.sort(1).values,dim=0,return_counts=True)
        result=localize_edges(coords,flags,(None,None),table.hashmap_lookup_3d_cuda,[4]*3,7,4)
        self.assertEqual(result["axis_edges_incidence_1_to_4"],[(counts==i).sum().item() for i in range(1,5)])
        self.assertEqual(sum(r["count"] for r in result["nonmanifold_bins"]),(counts>2).sum().item())
