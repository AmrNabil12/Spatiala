import tempfile
import unittest
from pathlib import Path
from tools.glb_display_check import read_glb, variants, write_glb


class GlbDisplayCheckTests(unittest.TestCase):
    def test_preserves_binary_and_geometry(self):
        doc = {"asset":{"version":"2.0"}, "materials":[{"alphaMode":"BLEND"}],
               "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],
               "accessors":[{"count":3},{"count":3}], "nodes":[{"mesh":0}]}
        rest = [(0x004E4942,b"abcd")]
        with tempfile.TemporaryDirectory() as root:
            for i, variant in enumerate(variants(doc)):
                path=Path(root)/f"{i}.glb"
                write_glb(path,variant,rest)
                reread, binary=read_glb(path)
                self.assertEqual(binary,rest)
                self.assertEqual(reread["accessors"],doc["accessors"])
                self.assertEqual(reread["nodes"],doc["nodes"])
                self.assertEqual(reread["meshes"],doc["meshes"])
                self.assertTrue(reread["materials"][0]["doubleSided"])
            self.assertEqual(doc["materials"],[{"alphaMode":"BLEND"}])
