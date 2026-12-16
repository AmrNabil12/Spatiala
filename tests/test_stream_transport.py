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

if __name__ == "__main__":
    unittest.main()
