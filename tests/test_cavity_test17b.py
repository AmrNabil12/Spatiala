import tempfile,unittest
from pathlib import Path
import numpy as np
from runpod.cavity_test17b import closed_links,component_signature,native_schedule,load_fixtures,validate_source_manifest,SOURCE_JOB,SOURCE_ATTEMPT,SOURCE_INDEX,SOURCE_PREFIX,quality


class CavityTest17BTests(unittest.TestCase):
    def setUp(self):
        self.f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],np.int32)
        self.v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],np.float32)
    def test_closed_link(self):
        self.assertEqual(closed_links(self.f,4)["invalid_interior_links"],0)
    def test_pinched_vertex(self):
        f=np.vstack((self.f,np.where(self.f==0,0,self.f+3)))
        self.assertEqual(closed_links(f,7)["invalid_interior_links"],1)
    def test_unused_vertex(self):
        self.assertEqual(closed_links(self.f,5)["unused_vertices"],1)
    def test_open_link_rejected(self):
        with self.assertRaises((ValueError,RuntimeError)):closed_links(self.f[:-1],4)
    def test_signature(self):
        offsets=np.array([[680,680,680]],np.int32)
        v=((self.v.astype(np.float64)+offsets[0])/1536-.5)*((1536+3)/1536)
        r=component_signature(v.astype(np.float32),self.f,offsets,1.)
        self.assertTrue(r["valid_fixture_boxes"])
        self.assertEqual(r["per_fixture"][0][0]["euler"],2)
        self.assertEqual(r["per_fixture"][0][0]["orientation"],1)
    def test_quality(self):
        self.assertGreater(quality(self.v,self.f,1.)["min_angle_degrees"]["min"],0)
    def test_schedule(self):
        class Fake:
            def __init__(self):self.i=iter([(8,100),(5,60),(4,24)]);self.calls=[]
            def num_faces(self):return 100
            def simplify_step(self,*a):self.calls.append(a);return next(self.i)
        x=Fake();r=native_schedule(x,25)
        self.assertTrue(r["reached"]);self.assertEqual([a[2] for a in x.calls],[1e-8,1e-7,1e-7])
    def test_source_identity(self):
        m=dict(job_id=SOURCE_JOB,attempt_id=SOURCE_ATTEMPT,index_sha256=SOURCE_INDEX,profile_prefix=SOURCE_PREFIX,complete=True,outcome="matched_dc_neighborhood_capture_completed")
        validate_source_manifest(m)
        with self.assertRaises((ValueError,RuntimeError)):validate_source_manifest(dict(m,complete=False))
    def test_invalid_pack(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.npz";p.write_bytes(b"bad")
            with self.assertRaises((ValueError,RuntimeError)):load_fixtures(p)


if __name__=="__main__":unittest.main()
