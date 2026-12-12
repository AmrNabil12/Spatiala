"""Versioned, secret-free queue and durable artifact contract shared with the worker."""
import hashlib
import json
import re
import struct
from pathlib import Path

SCHEMA_VERSION = 1
ID = re.compile(r'^[0-9a-f]{32}$')
SHA = re.compile(r'^[0-9a-f]{64}$')


def requires_high_capacity(pipeline_type, texture_size=2048):
    """Select the 1536 queue for high-resolution geometry or a 4096 texture atlas."""
    if pipeline_type not in ('512', '1024', '1024_cascade', '1536_cascade'):
        raise ValueError(f'Unknown pipeline: {pipeline_type}')
    return pipeline_type == '1536_cascade' or texture_size == 4096


def identifier(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError('Expected a 32-character lowercase hex job/attempt ID')
    return value


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(image_sha, params):
    if not isinstance(image_sha, str) or not SHA.fullmatch(image_sha):
        raise ValueError('Invalid input SHA256')
    body = {'schema_version': SCHEMA_VERSION, 'input_sha256': image_sha, 'params': params}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def validate_glb(path):
    with Path(path).open('rb') as stream:
        header = stream.read(12)
    if len(header) != 12:
        raise ValueError('Truncated GLB header')
    magic, version, size = struct.unpack('<4sII', header)
    if magic != b'glTF' or version != 2 or size != Path(path).stat().st_size:
        raise ValueError('Invalid GLB magic, version or length')
    return size


def validate_manifest(manifest, job_id, expected_fingerprint):
    identifier(job_id)
    if (manifest.get('schema_version') != SCHEMA_VERSION or manifest.get('status') != 'completed'
            or manifest.get('job_id') != job_id
            or manifest.get('request_fingerprint') != expected_fingerprint):
        raise ValueError('Completion manifest identity or fingerprint mismatch')
    attempt = identifier(manifest.get('attempt_id'))
    prefix = f'queue-jobs/{job_id}/attempts/{attempt}/'
    artifact = manifest.get('artifact', {})
    if (artifact.get('key') != prefix + 'mesh.glb'
            or type(artifact.get('bytes')) is not int or artifact['bytes'] < 12
            or not SHA.fullmatch(str(artifact.get('sha256', '')))):
        raise ValueError('Invalid artifact identity, size or checksum')
    profile = manifest.get('profile_prefix')
    if profile is not None and (not isinstance(profile, str)
            or not re.fullmatch(re.escape(prefix) + r'profile-[0-9a-f]{32}/', profile)):
        raise ValueError('Invalid profile prefix')
    if type(manifest.get('decoded_resolution')) is not int or manifest['decoded_resolution'] <= 0:
        raise ValueError('Missing actual decoded resolution')
    return manifest
