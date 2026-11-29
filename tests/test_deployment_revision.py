import os
from pathlib import Path
import subprocess
import sys
import unittest

from runpod.deployment_revision import validate_revision


COMMIT = 'bf8e45993e737d2d101746bb714e264c77dc2aac'
OTHER = 'd064ba96146d04bb9ae0077856a3aab4a0ec2ac8'


class DeploymentRevisionTests(unittest.TestCase):
    def test_unconfigured_worker_keeps_existing_startup_behavior(self):
        self.assertEqual(validate_revision({}), ('unknown', None))
        self.assertEqual(validate_revision({'SPATIALA_REVISION': COMMIT}), (COMMIT, None))

    def test_matching_commit_and_existing_case_aliases_are_accepted(self):
        for name in ('commit_id', 'COMMIT_ID', 'commit_ID'):
            for length in (7, 12, 40):
                with self.subTest(name=name, length=length):
                    expected = COMMIT[:length]
                    self.assertEqual(validate_revision({name: ' ' + expected.upper() + ' ',
                                     'SPATIALA_REVISION': COMMIT}), (COMMIT, expected))

    def test_malformed_hash_or_tag_cannot_silently_select_wrong_revision(self):
        for value in (COMMIT[:6], COMMIT + 'a', 'sha-' + COMMIT, 'not-a-commit'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, '7-40'):
                validate_revision({'commit_id': value, 'SPATIALA_REVISION': COMMIT})

    def test_valid_hex_with_wrong_prefix_is_rejected(self):
        for value in (COMMIT.replace('bf8', 'b8', 1), OTHER[:7]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'image_revision='):
                validate_revision({'commit_id': value, 'SPATIALA_REVISION': COMMIT})

    def test_stale_image_is_rejected_with_both_revision_values(self):
        with self.assertRaisesRegex(ValueError, f'commit_id={COMMIT}.*image_revision={OTHER}'):
            validate_revision({'commit_id': COMMIT, 'SPATIALA_REVISION': OTHER})

    def test_missing_build_revision_cannot_pass_requested_commit_check(self):
        with self.assertRaisesRegex(ValueError, 'image_revision=unknown'):
            validate_revision({'commit_id': COMMIT})

    def test_conflicting_aliases_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            validate_revision({'commit_id': COMMIT, 'COMMIT_ID': OTHER, 'SPATIALA_REVISION': COMMIT})

    def test_compatible_short_and_full_aliases_use_the_longest_check(self):
        self.assertEqual(validate_revision({'commit_id': COMMIT[:7], 'COMMIT_ID': COMMIT,
                         'SPATIALA_REVISION': COMMIT}), (COMMIT, COMMIT))

    def test_image_metadata_must_still_contain_a_full_revision(self):
        with self.assertRaisesRegex(ValueError, 'image_revision='):
            validate_revision({'commit_id': COMMIT[:7], 'SPATIALA_REVISION': COMMIT[:7]})

    def test_cli_rejects_stale_image_before_loading_any_gpu_packages(self):
        script = Path(__file__).resolve().parents[1] / 'runpod/deployment_revision.py'
        environment = dict(os.environ)
        for name in ('commit_id', 'COMMIT_ID', 'commit_ID'):
            environment.pop(name, None)
        environment.update(commit_id=COMMIT, SPATIALA_REVISION=OTHER)
        result = subprocess.run([sys.executable, '-S', str(script)], env=environment,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 78)
        self.assertIn(COMMIT, result.stderr)
        self.assertIn(OTHER, result.stderr)
        self.assertNotIn('Traceback', result.stderr)
