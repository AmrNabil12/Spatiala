"""Check the requested image revision before starting the GPU worker."""
import os
import re
import sys
from collections.abc import Mapping


def validate_revision(environment: Mapping[str, str]) -> tuple[str, str | None]:
    actual = environment.get('SPATIALA_REVISION', 'unknown').strip().lower()
    requested = {environment[name].strip().lower() for name in ('commit_id', 'COMMIT_ID', 'commit_ID')
                 if environment.get(name, '').strip()}
    if not requested:
        return actual, None
    if any(not re.fullmatch(r'[0-9a-f]{7,40}', value) for value in requested):
        raise ValueError('commit_id must contain 7-40 hexadecimal Git hash characters, without sha-.')
    expected = max(requested, key=len)
    if any(not expected.startswith(value) for value in requested):
        raise ValueError('Conflicting commit_id variables; keep one requested commit value.')
    if not re.fullmatch(r'[0-9a-f]{40}', actual) or not actual.startswith(expected):
        raise ValueError(
            f'Requested commit_id={expected}, but this image contains image_revision={actual}. '
            'Redeploy the endpoint after that build publishes. For the commit_id workflow, '
            'keep Container Image set to ghcr.io/amrnabil12/spatiala-trellis2:latest.')
    return actual, expected


def main() -> int:
    try:
        actual, expected = validate_revision(os.environ)
    except ValueError as error:
        print(f'[revision] ERROR: {error}', file=sys.stderr)
        return 78
    print(f'[revision] image_revision={actual} commit_id={expected or "unset"}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
