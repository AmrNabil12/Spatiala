"""CPU-only coverage for opt-in weight-loading concurrency."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from runpod.global_weights import GlobalWeights, hydration_workers, weight_load_threads

class FakeTorch:
    def __init__(self):
        self.n=2
        self.changes=[]
    def get_num_threads(self):
        return self.n
    def set_num_threads(self,n):
        self.n=n
        self.changes.append(n)

class WeightThreadsTests(unittest.TestCase):
    def test_max_and_explicit_hydration(self):
        self.assertEqual(hydration_workers("max",0),0)
        self.assertEqual(hydration_workers("max",23),23)
        self.assertEqual(hydration_workers("max",100),64)
        self.assertEqual(hydration_workers("8",23),8)
        for bad in ("0","65","invalid"):
            with self.assertRaises(ValueError):
                hydration_workers(bad,1)

    def test_restore_on_failure(self):
        fake=FakeTorch()
        with patch("runpod.global_weights.available_cpu_threads",return_value=12):
            with self.assertRaises(RuntimeError):
                with weight_load_threads(fake,"max") as info:
                    self.assertEqual(fake.n,12)
                    self.assertEqual(info["selected"],12)
                    raise RuntimeError("test")
            self.assertEqual(fake.n,2)
            with weight_load_threads(fake,"64"):
                self.assertEqual(fake.n,12)
            self.assertEqual(fake.n,2)
            with weight_load_threads(fake,"original"):
                self.assertEqual(fake.n,2)
        self.assertEqual(fake.changes,[12,2,12,2])

    def test_hydrate_max_preserves_bytes_and_reuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            remote=Path(tmp)/"remote"
            local=Path(tmp)/"local"
            rows={}
            for i in range(12):
                data=bytes([i])*4096
                digest=hashlib.sha256(data).hexdigest()
                relative="models--test--weights/blobs/"+digest
                src=remote/relative
                src.parent.mkdir(parents=True,exist_ok=True)
                src.write_bytes(data)
                rows[relative]={"bytes":len(data),"sha256":digest}
            (remote/"manifest.json").write_text(json.dumps(rows))
            with patch.dict(os.environ,{"SPATIALA_GLOBAL_HYDRATE_WORKERS":"max"}):
                cache=GlobalWeights(local,remote)
                self.assertTrue(cache.hydrate())
                self.assertEqual(cache.last_hydration["workers"],12)
                for path in rows:
                    self.assertEqual((local/path).read_bytes(),(remote/path).read_bytes())
                self.assertTrue(cache.hydrate())
                self.assertEqual(cache.last_hydration["workers"],0)
                self.assertEqual(cache.last_hydration["reused_blobs"],12)
