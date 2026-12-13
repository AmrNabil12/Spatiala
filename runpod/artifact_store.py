"""Durable publication on a required network mount. Claims are never stolen by time alone."""
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import shutil
import threading
import time
import uuid

try:
    from pipeline.job_protocol import identifier, sha256_file, validate_glb, validate_manifest
except ModuleNotFoundError:
    from job_protocol import identifier, sha256_file, validate_glb, validate_manifest


def sync_directory(path):
    if os.name == 'nt':
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.fsync(fd)
        except OSError as error:
            if error.errno not in {errno.EINVAL, errno.ENOTSUP}:
                raise
    finally:
        os.close(fd)


def publish_json(path, data):
    path = Path(path)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('x', encoding='utf-8') as stream:
            json.dump(data, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        sync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


class ArtifactStore:
    def __init__(self, root='/runpod-volume', *, require_mount=True, quota_bytes=None):
        self.root = Path(root).resolve()
        if not self.root.is_dir() or (require_mount and not os.path.ismount(self.root)):
            raise RuntimeError('A mounted /runpod-volume is required; no local storage fallback')
        if not os.access(self.root, os.W_OK):
            raise RuntimeError('Network volume is not writable')
        self.quota_bytes = quota_bytes

    def headroom(self, minimum=2 * 1024**3):
        if self.quota_bytes is None:
            raise RuntimeError('Set SPATIALA_VOLUME_QUOTA_BYTES to the provisioned volume quota')
        # df can describe a shared provider filesystem rather than this volume quota.
        used = sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file() and not p.is_symlink())
        if min(self.quota_bytes - used, shutil.disk_usage(self.root).free) < minimum:
            raise RuntimeError('Insufficient network volume quota/headroom; retain existing outputs')

    def job(self, job_id):
        path = self.root / 'queue-jobs' / identifier(job_id)
        if not path.resolve().is_relative_to(self.root):
            raise ValueError('Job path escapes mounted volume')
        return path

    def completion(self, job_id, fingerprint):
        path = self.job(job_id) / 'manifest.json'
        if not path.exists():
            return None
        result = validate_manifest(json.loads(path.read_text()), job_id, fingerprint)
        artifact = self.root / result['artifact']['key']
        if not artifact.resolve().is_relative_to(self.root):
            raise ValueError('Artifact escapes volume')
        if validate_glb(artifact) != result['artifact']['bytes'] or sha256_file(artifact) != result['artifact']['sha256']:
            raise ValueError('Published artifact failed integrity validation')
        return result

    @contextmanager
    def claim(self, job_id, fingerprint, queue_id):
        job = self.job(job_id)
        job.mkdir(parents=True, exist_ok=True)
        claim = job / 'claim'
        try:
            claim.mkdir()
        except FileExistsError:
            raise RuntimeError('Job ID already claimed; reconcile queue terminal state before an operator retry') from None
        # Leave this claim in place even on failure/crash. Never launch a duplicate GPU job.
        attempt = uuid.uuid4().hex
        directory = job / 'attempts' / attempt
        directory.mkdir(parents=True)
        if not directory.resolve().is_relative_to(self.root):
            raise ValueError('Attempt path escapes volume')
        owner = {'request_fingerprint': fingerprint, 'attempt_id': attempt, 'queue_id': queue_id}
        publish_json(claim / 'owner.json', owner)
        stop = threading.Event()
        def heartbeat():
            while not stop.wait(10):
                try:
                    publish_json(claim / 'heartbeat.json', {'time': time.time(), **owner})
                except OSError:
                    return
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            yield attempt, directory
        finally:
            stop.set()
            thread.join()

    def publish_glb(self, job_id, attempt, temporary):
        size = validate_glb(temporary)
        digest = sha256_file(temporary)
        # Windows FlushFileBuffers requires a writable handle.
        with Path(temporary).open('r+b' if os.name == 'nt' else 'rb') as stream:
            os.fsync(stream.fileno())
        destination = self.job(job_id) / 'attempts' / identifier(attempt) / 'mesh.glb'
        os.replace(temporary, destination)
        sync_directory(destination.parent)
        return {'key': destination.relative_to(self.root).as_posix(), 'bytes': size, 'sha256': digest}
