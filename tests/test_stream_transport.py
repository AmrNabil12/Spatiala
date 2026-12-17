"""CPU tests for chunk framing, corruption, duplicate delivery and cache mirroring."""
import json
import os
from pathlib import Path
import tempfile
import unittest
import uuid
from unittest.mock import patch

from pipeline.stream_protocol import CHUNK, Receiver, file_info, frames
from runpod.global_weights import GlobalWeights

class StreamTests(unittest.TestCase):
    def test_round_trip_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "transport-test.bin"
            source.write_bytes(os.urandom(CHUNK * 2 + 13))
            info = file_info(source)
            job, attempt = uuid.uuid4().hex, uuid.uuid4().hex
            out = root / "out"
            r = Receiver(out, job)
            chunks = list(frames(source, info, job, attempt))
            r.accept(chunks[1])
            r = Receiver(out, job)
            r.accept(chunks[1])
            r.accept(chunks[0])
            final = {"v": 1, "kind": "final", "job": job, "attempt": attempt,
                     "files": [info], "result": {"status": "completed"}}
            r.accept(final)
            self.assertFalse(r.ready(r.final()))
            with self.assertRaises(ValueError):
                r.accept({**chunks[2], "sha256": "0" * 64})
            with self.assertRaises(ValueError):
                r.accept({**chunks[2], "attempt": uuid.uuid4().hex})
            r.accept(chunks[2])
            r.assemble(r.final())
            self.assertEqual(source.read_bytes(), (out / source.name).read_bytes())
            self.assertTrue(all(len(json.dumps(x).encode()) < 1_000_000 for x in chunks))

    def test_cache_blob_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local, remote, restored = root / "local", root / "remote", root / "restored"
            p = Path("models--org--model") / "blobs" / ("a" * 64)
            (local / p).parent.mkdir(parents=True)
            (local / p).write_bytes(b"model")
            (local / "token").write_text("do not copy")
            with patch.dict(os.environ, {"SPATIALA_GLOBAL_CACHE_SEED": "1"}):
                self.assertTrue(GlobalWeights(local, remote).seed())
                self.assertFalse(GlobalWeights(local, remote).seed())
            self.assertTrue(GlobalWeights(restored, remote).hydrate())
            self.assertEqual((restored / p).read_bytes(), b"model")
            self.assertFalse((remote / "token").exists())
            (remote / p).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                GlobalWeights(root / "bad", remote).hydrate()

    def test_parallel_cache_hydration_and_corruption_cleanup(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote, restored = root / "remote", root / "restored"
            rows = {}
            for i in range(6):
                name = f"models--org--model/blobs/{i:064x}"
                payload = bytes([i]) * (4096 + i)
                p = remote / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload)
                rows[name] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            (remote / "manifest.json").write_text(json.dumps(rows))
            with patch.dict(os.environ, {"SPATIALA_GLOBAL_HYDRATE_WORKERS": "4"}):
                self.assertTrue(GlobalWeights(restored, remote).hydrate())
                for name in rows:
                    self.assertEqual((remote / name).read_bytes(), (restored / name).read_bytes())
                self.assertTrue(GlobalWeights(restored, remote).hydrate())
                bad = next(iter(rows))
                (remote / bad).write_bytes(b"corrupt")
                failed = root / "failed"
                with self.assertRaisesRegex(ValueError, "checksum"):
                    GlobalWeights(failed, remote).hydrate()
                self.assertFalse((failed / bad).exists())
                self.assertEqual(list(failed.rglob(".hydrate-*")), [])
            with patch.dict(os.environ, {"SPATIALA_GLOBAL_HYDRATE_WORKERS": "65"}):
                with self.assertRaisesRegex(ValueError, "1-64"):
                    GlobalWeights(root / "invalid", remote).hydrate()

    def test_probe_worker_and_client(self):
        from types import SimpleNamespace
        from runpod.stream_worker import StreamWorker
        from pipeline.stream_client import StreamClient
        from pipeline.runpod_queue_client import save_receipt
        from pipeline.stream_protocol import TRANSPORT
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = uuid.uuid4().hex
            settings = SimpleNamespace(endpoint_id="testendpoint", timeout_seconds=10,
                                       poll_interval=.05, api_key="test-only")
            c = StreamClient(settings)
            receipt = root / "job-receipt.json"
            save_receipt(receipt, {"schema_version": 1, "client_job_id": job,
                "probe_mib": 2, "transport": TRANSPORT, "endpoint_id": settings.endpoint_id,
                "queue_id": "testqueue", "state": "IN_QUEUE"})
            with patch.dict(os.environ, {"SPATIALA_STREAM_WORKDIR": str(root)}):
                chunks = list(StreamWorker()({"input": {"transport": TRANSPORT,
                                    "client_job_id": job, "probe_mib": 2}}))
            responses = [{"status": "IN_PROGRESS", "stream": [{"output": f}]} for f in chunks]
            with patch.object(c, "_api", side_effect=responses) as api:
                result = c.download(receipt, root / "transport-test.bin")
            self.assertEqual(result["state"], "LOCAL_VERIFIED")
            self.assertEqual((root / "transport-test.bin").stat().st_size, 2 * 1024**2)
            self.assertEqual(api.call_count, len(chunks))
            self.assertFalse((root / ".stream-parts").exists())

if __name__ == "__main__":
    unittest.main()
