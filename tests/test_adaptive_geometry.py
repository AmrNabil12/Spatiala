import os
import unittest
from unittest.mock import patch
import torch

from runpod.geometry_guard import rollback_schedule
from runpod.direct_remesh import interpolate_projection,_candidate_values


class FakeNative:
    def __init__(self):
        self.num_faces=100
        self.cu_mesh=self
    def simplify_step(self,edge,skinny,cost,timing):
        self.num_faces-=10 if cost>=1e-9 else 2
        return 0,self.num_faces


class AdaptiveGeometryTests(unittest.TestCase):
    def test_trial_projection_is_not_cumulative(self):
        base=torch.tensor([[0.,0.,0.],[1.,2.,3.]])
        targets=base+1
        copy=base.clone()
        first=interpolate_projection(base,targets,.5,chunk=1)
        second=interpolate_projection(base,targets,.85,chunk=1)
        self.assertTrue(torch.equal(base,copy))
        torch.testing.assert_close(first,copy+.5)
        torch.testing.assert_close(second,copy+.85)
        with self.assertRaises(ValueError):
            interpolate_projection(base,targets,1.2)

    def test_trial_config_bounds(self):
        with patch.dict(os.environ,{"CANDIDATES":"0.5,0.5,0.85"}):
            self.assertEqual(_candidate_values("CANDIDATES","0",0,1,3),[.5,.85])
        with patch.dict(os.environ,{"CANDIDATES":"nan"}):
            with self.assertRaises(ValueError):
                _candidate_values("CANDIDATES","0",0,1,3)

    def test_rollback_restores_last_accepted_and_reduces_cost(self):
        mesh=FakeNative()
        restored=[]
        reports=[]
        def restore(m,s):
            restored.append(s)
            m.num_faces=s
        def evaluate(m,b,s):
            return {"pass":b!=2}
        r=rollback_schedule(mesh,80,snapshot=lambda m:m.num_faces,restore=restore,
            evaluate=evaluate,persist=reports.append,cost_start=1e-9,cost_max=1e-8,
            max_steps=30,max_rollbacks=3,edge_penalty=0,skinny_penalty=0,
            guard=lambda:None,batch_fraction=.10,batch_steps=1)
        self.assertEqual(restored,[90])
        self.assertTrue(r["target_reached"])
        self.assertEqual(mesh.num_faces,80)
        self.assertEqual(r["rollbacks"],1)
        self.assertTrue(any(x.get("threshold")==2.5e-10 for x in r["history"]))

    def test_unreachable_target_remains_failure(self):
        mesh=FakeNative()
        r=rollback_schedule(mesh,10,snapshot=lambda m:m.num_faces,
            restore=lambda m,s:setattr(m,"num_faces",s),
            evaluate=lambda *args:{"pass":False},persist=lambda _:None,
            cost_start=1e-9,cost_max=1e-6,max_steps=10,max_rollbacks=1,
            edge_penalty=0,skinny_penalty=0,guard=lambda:None)
        self.assertFalse(r["target_reached"])
        self.assertEqual(mesh.num_faces,100)
        self.assertEqual(r["actual_faces"],100)


    def test_reprobe_only_after_accepted_progress_and_single_step(self):
        mesh=FakeNative()
        def step(edge,skinny,cost,timing):
            mesh.num_faces-=1
            return 0,mesh.num_faces
        mesh.cu_mesh.simplify_step=step
        mesh.num_faces=1000
        r=rollback_schedule(mesh,994,snapshot=lambda m:m.num_faces,
            restore=lambda m,s:setattr(m,"num_faces",s),
            evaluate=lambda m,b,s:{"pass":b!=2},persist=lambda _:None,
            cost_start=1e-9,cost_max=2e-9,max_steps=30,max_rollbacks=3,
            edge_penalty=0,skinny_penalty=0,guard=lambda:None,batch_steps=1)
        self.assertTrue(r["target_reached"])
        probes=[x for x in r["history"] if x.get("decision")=="probe"]
        self.assertTrue(probes)
        self.assertLess(probes[0]["faces"],999)
        self.assertEqual(probes[0]["batch_steps"],1)
        self.assertLessEqual(max(x["threshold"] for x in r["history"] if "threshold" in x),2e-9)


    def test_positive_progress_at_absolute_cap_does_not_stop(self):
        mesh=FakeNative()
        mesh.num_faces=1000
        def step(edge,skinny,cost,timing):
            mesh.num_faces-=1
            return 0,mesh.num_faces
        mesh.cu_mesh.simplify_step=step
        r=rollback_schedule(mesh,995,snapshot=lambda m:m.num_faces,
            restore=lambda m,s:setattr(m,"num_faces",s),
            evaluate=lambda *args:{"pass":True},persist=lambda _:None,
            cost_start=1e-9,cost_max=1e-9,max_steps=10,max_rollbacks=1,
            edge_penalty=0,skinny_penalty=0,guard=lambda:None,batch_steps=1)
        self.assertTrue(r["target_reached"])
        self.assertEqual(r["stop_reason"],"target_reached")


    def test_low_step_yield_advances_only_after_quality_acceptance(self):
        mesh=FakeNative()
        mesh.num_faces=10000
        events=[]
        def step(edge,skinny,cost,timing):
            events.append(("step",cost))
            # The first step at the initial cost is productive; later steps
            # are positive but each <1%, despite >1% aggregate reduction.
            mesh.num_faces-=500 if len(events)==1 else 5
            return 0,mesh.num_faces
        def evaluate(m,b,s):
            events.append(("audit",b))
            return {"pass":True}
        mesh.cu_mesh.simplify_step=step
        r=rollback_schedule(mesh,1,snapshot=lambda m:m.num_faces,
            restore=lambda m,s:setattr(m,"num_faces",s),
            evaluate=evaluate,persist=lambda _:None,cost_start=1e-9,
            cost_max=4e-9,max_steps=8,max_rollbacks=1,edge_penalty=0,
            skinny_penalty=0,guard=lambda:None,batch_steps=12,
            step_yield_fraction=.01,step_yield_patience=2)
        self.assertEqual(events[:5],[("step",1e-9)]*3+[("audit",1),("step",2e-9)])
        self.assertEqual(r["steps"],8)
        self.assertEqual(r["stop_reason"],"step_limit")
        self.assertTrue(any(x.get("batch_end")=="low_step_yield" for x in r["history"]))
        self.assertLessEqual(max(x["threshold"] for x in r["history"] if "threshold" in x),4e-9)

    def test_low_yield_rejection_restores_before_lower_cost(self):
        mesh=FakeNative()
        mesh.num_faces=1000
        costs=[]
        restored=[]
        def step(edge,skinny,cost,timing):
            costs.append(cost)
            mesh.num_faces-=1
            return 0,mesh.num_faces
        def restore(m,s):
            restored.append(s)
            m.num_faces=s
        mesh.cu_mesh.simplify_step=step
        r=rollback_schedule(mesh,1,snapshot=lambda m:m.num_faces,restore=restore,
            evaluate=lambda m,b,s:{"pass":b!=1},persist=lambda _:None,
            cost_start=1e-9,cost_max=1e-6,max_steps=4,max_rollbacks=2,
            edge_penalty=0,skinny_penalty=0,guard=lambda:None,batch_steps=12,
            step_yield_fraction=.01,step_yield_patience=2)
        self.assertEqual(restored,[1000])
        self.assertEqual(costs[:3],[1e-9,1e-9,2.5e-10])
        self.assertEqual(r["rollbacks"],1)
        self.assertEqual(r["actual_faces"],998)

    def test_low_yield_at_absolute_ceiling_does_not_force_extra_audits(self):
        mesh=FakeNative()
        mesh.num_faces=1000
        audits=[]
        def step(edge,skinny,cost,timing):
            mesh.num_faces-=1
            return 0,mesh.num_faces
        mesh.cu_mesh.simplify_step=step
        def evaluate(m,b,s):
            audits.append(s)
            return {"pass":True}
        r=rollback_schedule(mesh,990,snapshot=lambda m:m.num_faces,
            restore=lambda m,s:setattr(m,"num_faces",s),
            evaluate=evaluate,persist=lambda _:None,cost_start=1e-9,
            cost_max=1e-9,max_steps=20,max_rollbacks=1,edge_penalty=0,
            skinny_penalty=0,guard=lambda:None,batch_steps=12,
            step_yield_fraction=.01,step_yield_patience=2)
        self.assertTrue(r["target_reached"])
        self.assertEqual(audits,[10])
