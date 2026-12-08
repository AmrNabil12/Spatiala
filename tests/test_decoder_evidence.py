import tempfile
import unittest
from pathlib import Path
import numpy as np
from runpod.decoder_evidence import Evidence,children,convolution_reference,analyze,digest,smoke_test,read_rows

class DecoderEvidenceTests(unittest.TestCase):
    def test_smoke(self):
        self.assertTrue(smoke_test())

    def test_convolution_and_independent_neighbors(self):
        c=np.array([[0,1,1,1],[0,2,1,1]],np.int32)
        d=dict(neighbor_map=np.array([[-1,0,1]]),input_ids=np.array([0,1]),
               input_feats=np.array([[2],[3]],np.float16),input_coords=c,
               coords=c[:1],weight=np.ones((1,3,1,1,1),np.float16),
               bias=np.array([1],np.float16),output=np.array([[6]],np.float16),
               dilation=np.ones(3,np.int64),spatial_shape=np.array([4,4,4]))
        r,_=convolution_reference(d)
        self.assertEqual(r["max_abs"],0)
        self.assertEqual(r["wrong_present_neighbors"],0)
        with tempfile.TemporaryDirectory() as root:
            e=Evidence(root,{})
            e.save("shape-final-coords",dict(coords=c))
            e.save("conv-001",d,phase="shape",level=4,coord_sha256=digest(c))
            report=analyze(e.root)["reports"][0]
            self.assertEqual(report["full_neighbor_mismatches"],0)
            d["neighbor_map"][0,2]=-1
            d["output"][0,0]=3
            # The CPU arithmetic matches a faulty map, but the independent
            # full-coordinate check must identify its missing neighbor.
            e.save("conv-002",d,phase="shape",level=4,coord_sha256=digest(c))
            reports=analyze(e.root)["reports"]
            self.assertEqual(reports[1]["max_abs"],0)
            self.assertEqual(reports[1]["full_neighbor_mismatches"],1)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as root:
            e=Evidence(root,{})
            e.save("shape-latent",dict(coords=np.zeros((1,4),np.int32)))
            (e.root/"shape-latent.npz").write_bytes(b"bad")
            with self.assertRaises(ValueError): analyze(e.root)

    def test_cpu_torch_row_read(self):
        import torch
        x=torch.arange(200,dtype=torch.float16).reshape(100,2)
        np.testing.assert_array_equal(read_rows(x,[90,3,90,0]),x[[90,3,90,0]].numpy())

    def test_invalid_requests(self):
        from runpod.decoder_diagnostic_job import validate_request
        body=dict(diagnostic="capture-shape",schema_version=1,client_job_id="a"*32,
                  source_job_id="b"*32,input_sha256="c"*64,params={"pipeline_type":"1536_cascade"})
        self.assertEqual(validate_request(body)[0],"a"*32)
        for key,value in (("diagnostic","other"),("source_job_id","../escape"),("schema_version",True),
                          ("client_job_id","b"*32),("params",{"pipeline_type":"1024"})):
            with self.subTest(key=key):
                with self.assertRaises(ValueError): validate_request(dict(body,**{key:value}))
