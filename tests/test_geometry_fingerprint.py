import hashlib
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from runpod.geometry_fingerprint import fingerprint_value


class GeometryFingerprintTests(unittest.TestCase):
    def test_cpu_hash_is_exact_and_read_only(self):
        value = torch.arange(24, dtype=torch.float16).reshape(4,6).transpose(0,1)
        clone = value.clone()
        expected = hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()
        self.assertEqual(fingerprint_value(value)["sha256"], expected)
        self.assertTrue(torch.equal(value,clone))
        self.assertFalse(value.is_contiguous())

    def test_mesh_hash_detects_changed_face_and_does_not_mutate(self):
        mesh = SimpleNamespace(vertices=np.array([[0,0,0],[1,0,0],[0,1,0]],dtype=np.float32),
                               faces=np.array([[0,1,2]],dtype=np.int32))
        before = fingerprint_value(mesh)
        self.assertEqual(before, fingerprint_value(mesh))
        mesh.faces = mesh.faces[:,::-1]
        after = fingerprint_value(mesh)
        self.assertEqual(before["vertices"], after["vertices"])
        self.assertNotEqual(before["faces"], after["faces"])

    def test_bfloat16_hash_uses_raw_bytes(self):
        x = torch.arange(8,dtype=torch.bfloat16)
        self.assertEqual(fingerprint_value(x)["sha256"],
                         hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest())
