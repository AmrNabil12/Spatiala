"""Local HF cache with explicit single-writer, immutable Global Volume seed.
Only content-addressed HF blobs are mirrored; never tokens, locks or symlinks.
HF stays online to reconstruct snapshots and resolve metadata.
"""
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

LOG = logging.getLogger(__name__)
BLOB = re.compile(r"[a-f0-9]{40}|[a-f0-9]{64}")
REPO = re.compile(r"models--[A-Za-z0-9_.-]+--[A-Za-z0-9_.-]+")

def blob_path(relative):
    p = Path(relative)
    if len(p.parts) != 3 or not REPO.fullmatch(p.parts[0]) or p.parts[1] != "blobs" or not BLOB.fullmatch(p.parts[2]):
        raise ValueError("Invalid cached blob path")
    return p

def copy_checked(src, dst, expected=None):
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    count = 0
    with src.open("rb") as inp, dst.open("wb") as out:
        while True:
            block = inp.read(4 * 1024**2)
            if not block:
                break
            out.write(block)
            h.update(block)
            count += len(block)
    info = {"bytes": count, "sha256": h.hexdigest()}
    if expected is not None and info != expected:
        dst.unlink(missing_ok=True)
        raise ValueError("Global cache blob checksum mismatch")
    return info

class GlobalWeights:
    def __init__(self, local=None, remote=None):
        self.local = Path(local or os.environ["HF_HUB_CACHE"])
        self.remote = Path(remote or "/runpod-volume/spatiala-hf-blobs-v1")
        self.manifest = self.remote / "manifest.json"

    def hydrate(self):
        started = time.monotonic()
        if not self.manifest.is_file():
            LOG.info("Global weight mirror not initialized; using Hugging Face download")
            return False
        rows = json.loads(self.manifest.read_text())
        if not isinstance(rows, dict) or not rows:
            raise ValueError("Invalid Global Volume cache manifest")
        workers = int(os.getenv("SPATIALA_GLOBAL_HYDRATE_WORKERS", "1"))
        if not 1 <= workers <= 8:
            raise ValueError("Global hydration workers must be 1-8")
        tasks = []
        reused = 0
        for relative, info in rows.items():
            path = blob_path(relative)
            if (not isinstance(info, dict) or set(info) != {"bytes", "sha256"}
                    or type(info["bytes"]) is not int or info["bytes"] < 0
                    or not re.fullmatch(r"[a-f0-9]{64}", str(info["sha256"]))):
                raise ValueError("Invalid Global Volume blob metadata")
            source, dest = self.remote / path, self.local / path
            if dest.exists():
                # Local HF cache owns its existing blobs; don't overwrite live files.
                if not dest.is_file() or dest.stat().st_size != info["bytes"]:
                    raise ValueError("Existing local cache blob size mismatch")
                reused += 1
                continue
            tasks.append((source, dest, info))
        # Start the largest independent files first to minimize the long tail.
        tasks.sort(key=lambda row: row[2]["bytes"], reverse=True)
        def hydrate_one(task):
            source, dest, info = task
            dest.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".hydrate-", dir=dest.parent)
            os.close(fd)
            temp = Path(name)
            t = time.monotonic()
            try:
                copy_checked(source, temp, info)
                # Only a verified complete file may enter HF's blob namespace.
                # Hard link is atomic and will not overwrite a competing writer.
                try:
                    os.link(temp, dest)
                except FileExistsError:
                    raise RuntimeError("Concurrent local cache writer during hydration") from None
                elapsed = time.monotonic() - t
                LOG.info("Global blob hydrated: %s bytes=%d seconds=%.3f",
                         source.name, info["bytes"], elapsed)
                return info["bytes"]
            finally:
                temp.unlink(missing_ok=True)
        active = min(workers, len(tasks))
        LOG.info("Global hydration started: blobs=%d reused=%d workers=%d bytes=%d",
                 len(tasks), reused, active, sum(row[2]["bytes"] for row in tasks))
        if active > 1:
            with ThreadPoolExecutor(max_workers=active) as pool:
                copied = sum(pool.map(hydrate_one, tasks))
        else:
            copied = sum(hydrate_one(task) for task in tasks)
        elapsed = time.monotonic() - started
        LOG.info("Global weight mirror hydrated: %d blobs; copied=%d reused=%d workers=%d bytes=%d seconds=%.3f MiB/s=%.2f",
                 len(rows), len(tasks), reused, active, copied, elapsed,
                 copied / 1024**2 / max(elapsed, .001))
        return True

    def seed(self):
        if self.manifest.exists():
            return False
        if os.getenv("SPATIALA_GLOBAL_CACHE_SEED", "0") != "1":
            return False
        # Operator must seed with exactly one worker and no other endpoint running.
        rows = {}
        for src in sorted(self.local.glob("models--*/blobs/*")):
            if not src.is_file() or src.is_symlink() or not BLOB.fullmatch(src.name):
                continue
            relative = src.relative_to(self.local)
            blob_path(str(relative))
            rows[relative.as_posix()] = copy_checked(src, self.remote / relative)
        if not rows:
            raise RuntimeError("No complete Hugging Face blobs to seed")
        # No locking, symlinks or rename on the object-backed volume.
        # Publish the manifest last; readers never hydrate incomplete seeds.
        with self.manifest.open("w", encoding="utf-8") as out:
            json.dump(rows, out, sort_keys=True)
        LOG.info("Global weight mirror initialized: %d blobs", len(rows))
        return True
