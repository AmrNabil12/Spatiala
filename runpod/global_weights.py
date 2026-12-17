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
from contextlib import contextmanager

LOG = logging.getLogger(__name__)
BLOB = re.compile(r"[a-f0-9]{40}|[a-f0-9]{64}")
REPO = re.compile(r"models--[A-Za-z0-9_.-]+--[A-Za-z0-9_.-]+")

# Each copy owns at most two 4 MiB read buffers at a time. 64 concurrent
# copies bound buffer memory to about 512 MiB, excluding OS page cache.
MAX_HYDRATE_WORKERS = 64

def hydration_workers(value, pending):
    """max schedules every missing blob up to the bounded I/O pool limit."""
    if value == "max":
        requested = MAX_HYDRATE_WORKERS
    else:
        requested = int(value)
        if not 1 <= requested <= MAX_HYDRATE_WORKERS:
            raise ValueError("Global hydration workers must be 1-64 or max")
    return min(requested, pending)

def available_cpu_threads():
    """Respect both the worker's CPU affinity and its cgroup CPU quota."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    # Container Linux normally exposes the effective quota at this path.
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, int(quota)//int(period)))
    except (OSError, ValueError, ZeroDivisionError):
        try:
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if quota > 0:
                count = min(count, max(1, quota//period))
        except (OSError, ValueError, ZeroDivisionError):
            pass
    return max(1,count)

@contextmanager
def weight_load_threads(torch, setting=None):
    """Temporarily raise CPU intra-op threads; no concurrent constructors."""
    setting = os.getenv("SPATIALA_WEIGHT_LOAD_THREADS","original") if setting is None else setting
    if setting == "original":
        yield None
        return
    original = torch.get_num_threads()
    available = available_cpu_threads()
    if setting == "max":
        selected = available
    else:
        requested = int(setting)
        if requested < 1:
            raise ValueError("Weight load threads must be positive, max or original")
        selected = min(requested,available)
    LOG.info("Weight load CPU threads: original=%d selected=%d available=%d",
             original,selected,available)
    try:
        if selected != original:
            torch.set_num_threads(selected)
        yield {"original":original,"selected":selected,"available":available}
    finally:
        if torch.get_num_threads() != original:
            torch.set_num_threads(original)
        LOG.info("Weight load CPU threads restored: %d",original)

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
        self.last_hydration = None

    def hydrate(self):
        started = time.monotonic()
        if not self.manifest.is_file():
            LOG.info("Global weight mirror not initialized; using Hugging Face download")
            return False
        rows = json.loads(self.manifest.read_text())
        if not isinstance(rows, dict) or not rows:
            raise ValueError("Invalid Global Volume cache manifest")
        setting = os.getenv("SPATIALA_GLOBAL_HYDRATE_WORKERS", "1")
        # Validate even on a warm cache.
        hydration_workers(setting, 0)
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
        active = hydration_workers(setting,len(tasks))
        LOG.info("Global hydration started: blobs=%d reused=%d workers=%d bytes=%d",
                 len(tasks), reused, active, sum(row[2]["bytes"] for row in tasks))
        if active > 1:
            with ThreadPoolExecutor(max_workers=active) as pool:
                copied = sum(pool.map(hydrate_one, tasks))
        else:
            copied = sum(hydrate_one(task) for task in tasks)
        elapsed = time.monotonic() - started
        self.last_hydration = {"setting":setting,"workers":active,"copied_blobs":len(tasks),
                               "reused_blobs":reused,"bytes":copied,"seconds":elapsed,
                               "mib_per_s":copied / 1024**2 / max(elapsed,.001)}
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
