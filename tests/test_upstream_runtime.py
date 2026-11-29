"""Verify the deployed model/export source remains the imported Microsoft code."""
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class UpstreamRuntimeTests(unittest.TestCase):
    def test_retained_runtime_matches_recorded_microsoft_revision(self):
        manifest = json.loads((ROOT / 'tests/upstream_runtime_hashes.json').read_text(encoding='utf-8'))
        for relative, expected in manifest['files'].items():
            with self.subTest(path=relative):
                data = (ROOT / relative).read_bytes().replace(b'\r\n', b'\n')
                actual = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
                self.assertEqual(actual, expected, f"Runtime differs from Microsoft {manifest['revision']}")
