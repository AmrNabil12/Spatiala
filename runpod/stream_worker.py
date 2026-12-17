"""Experimental stream transport. Reuse the original queue engine on private local disk."""
import base64
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
import time
import uuid
import zipfile

if __package__:
    from .artifact_store import ArtifactStore
    from .queue_handler import QueueWorker
    from .global_weights import GlobalWeights
    from pipeline.job_protocol import identifier
    from pipeline.stream_protocol import TRANSPORT, DRIVE_TRANSPORT, MAX_INPUT, file_info, frames
else:
    from artifact_store import ArtifactStore
    from queue_handler import QueueWorker
    from global_weights import GlobalWeights
    from job_protocol import identifier
    from stream_protocol import TRANSPORT, DRIVE_TRANSPORT, MAX_INPUT, file_info, frames

LOG = logging.getLogger(__name__)

def collect_reports(directory, attempt_dir):
    paths = [attempt_dir / n for n in ("device-memory.json", "performance-timing.json")]
    paths = [p for p in paths if p.is_file()]
    # Bound extra diagnostic traffic. Keep the regular reports separate.
    allowed = {"events.jsonl", "nvidia-smi-before.txt", "nvidia-smi-oom.txt",
               "memory-summary.txt", "traceback.txt", "live-tensors.jsonl", "snapshot.pickle"}
    candidates = sorted(p for p in attempt_dir.glob("profile-*/*") if p.is_file() and p.name in allowed)
    stage_files = sorted(p for p in (attempt_dir / "geometry-depth").glob("*") if p.is_file()
                         and p.suffix in (".json", ".png", ".npz"))
    material_files = sorted(p for p in (attempt_dir / "material-trace").glob("*") if p.is_file()
                            and p.suffix in (".json", ".npz"))
    texture_report = attempt_dir / "texture-noise-report.json"
    replay_files = sorted(p for p in (attempt_dir / "texture-replay").glob("*")
                          if p.is_file() and p.suffix in (".json", ".npy"))
    omitted = []
    if candidates or stage_files or material_files or texture_report.is_file() or replay_files:
        archive = directory / "diagnostics.zip"
        used = 0
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in candidates:
                if used + p.stat().st_size > 64 * 1024**2:
                    omitted.append(str(p.relative_to(attempt_dir)))
                    continue
                z.write(p, p.relative_to(attempt_dir).as_posix())
                used += p.stat().st_size
            # Separate bounded diagnostic allowance; never truncate an individual file.
            stage_bytes = 0
            for p in stage_files:
                if stage_bytes + p.stat().st_size > 256 * 1024**2:
                    omitted.append(str(p.relative_to(attempt_dir)))
                    continue
                z.write(p, p.relative_to(attempt_dir).as_posix())
                stage_bytes += p.stat().st_size
            if texture_report.is_file():
                z.write(texture_report, texture_report.name)
            material_bytes = 0
            for p in material_files:
                if material_bytes + p.stat().st_size > 384 * 1024**2:
                    omitted.append(str(p.relative_to(attempt_dir)))
                    continue
                z.write(p, p.relative_to(attempt_dir).as_posix())
                material_bytes += p.stat().st_size
            replay_bytes = 0
            for p in replay_files:
                if replay_bytes + p.stat().st_size > 1025 * 1024**2:
                    omitted.append(str(p.relative_to(attempt_dir)))
                    continue
                z.write(p, p.relative_to(attempt_dir).as_posix())
                replay_bytes += p.stat().st_size
        paths.append(archive)
    return paths, omitted

class StreamWorker:
    def __init__(self, worker=None, cache=None):
        self.worker = worker or QueueWorker()
        self.cache = cache
        self.hydrated = False
        self.lock = threading.Lock()

    def __call__(self, event):
        body = event.get("input")
        if not isinstance(body, dict) or body.get("transport") not in (TRANSPORT, DRIVE_TRANSPORT):
            raise ValueError("This endpoint requires stream or Drive transport")
        want_drive = body["transport"] == DRIVE_TRANSPORT
        if want_drive and os.getenv("SPATIALA_TRANSPORT") != DRIVE_TRANSPORT:
            raise ValueError("Drive transport must be enabled on the endpoint")
        job = identifier(body.get("client_job_id"))
        attempt = uuid.uuid4().hex
        root = os.environ.get("SPATIALA_STREAM_WORKDIR") or None
        with self.lock, tempfile.TemporaryDirectory(prefix="spatiala-", dir=root) as scratch:
            directory = Path(scratch)
            started = time.monotonic()
            paths = []
            if "probe_mib" in body:
                if set(body) != {"transport", "client_job_id", "probe_mib"} or type(body["probe_mib"]) is not int or not 1 <= body["probe_mib"] <= 200:
                    raise ValueError("Probe must be 1-200 MiB")
                p = directory / "transport-test.bin"
                with p.open("wb") as f:
                    for _ in range(body["probe_mib"]):
                        f.write(os.urandom(1024**2))
                paths = [p]
                result = {"status": "completed", "probe": True}
            else:
                if set(body) != {"transport", "schema_version", "client_job_id", "input_sha256", "params", "image_b64"}:
                    raise ValueError("Invalid streaming generation request")
                encoded = body["image_b64"]
                if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_INPUT + 2) // 3):
                    raise ValueError("Input exceeds inline request budget")
                image = base64.b64decode(encoded, validate=True)
                if not 0 < len(image) <= MAX_INPUT or hashlib.sha256(image).hexdigest() != body["input_sha256"]:
                    raise ValueError("Input checksum or size mismatch")
                store = ArtifactStore(directory, require_mount=False, quota_bytes=20 * 1024**3)
                staged = store.job(job)
                staged.mkdir(parents=True)
                (staged / "input.png").write_bytes(image)
                self.worker.store = store
                result = None
                hydration_seconds = 0.0
                hydration_attempted = False
                try:
                    if self.cache is None:
                        self.cache = GlobalWeights()
                    if not self.hydrated:
                        hydration_attempted = True
                        hydrate_started = time.monotonic()
                        try:
                            self.cache.hydrate()
                            self.hydrated = True
                        finally:
                            hydration_seconds = time.monotonic() - hydrate_started
                    original = {k: body[k] for k in ("schema_version", "client_job_id", "input_sha256", "params")}
                    result = self.worker({**event, "input": original})
                    # Seed only under the explicit single-writer flag, after a successful load/generation.
                    try:
                        self.cache.seed()
                    except Exception:
                        LOG.exception("Global weight seed failed; generated output remains valid")
                        result["cache_seed_failed"] = True
                    paths.append(directory / result["artifact"]["key"])
                except Exception as exc:
                    LOG.exception("Stream generation failed")
                    result = {"status": "failed", "job_id": job, "error_type": type(exc).__name__}
                finally:
                    self.worker.store = None
                result["global_hydration_seconds"] = hydration_seconds
                result["global_hydration_attempted"] = hydration_attempted
                result["global_hydration_details"] = (getattr(self.cache,"last_hydration",None)
                                                      if hydration_attempted else None)
                attempts = list((staged / "attempts").glob("*"))
                if len(attempts) == 1:
                    reports, omitted = collect_reports(directory, attempts[0])
                    paths.extend(reports)
                    result["omitted_diagnostics"] = omitted
            infos = [file_info(p) for p in paths]
            result["worker_seconds_before_stream"] = time.monotonic() - started
            if want_drive and paths:
                upload_start = time.monotonic()
                try:
                    if __package__:
                        from pipeline.drive_store import publish_drive
                    else:
                        from drive_store import publish_drive
                    completed = publish_drive(paths, infos, result, directory, job, attempt)
                except Exception as exc:
                    # Never log exception text: it may contain OAuth or resumable session URLs.
                    LOG.warning("Drive upload failed (%s); using stream fallback", type(exc).__name__)
                    result.update(delivery="stream_fallback", drive_error_type=type(exc).__name__,
                                  drive_failed_seconds=time.monotonic() - upload_start)
                else:
                    LOG.info("Drive delivery complete: %.2f seconds", completed["drive_total_upload_seconds"])
                    yield {"v": 1, "kind": "final", "job": job, "attempt": attempt,
                           "files": [], "result": completed}
                    return
            elif want_drive:
                result["delivery"] = "stream_fallback"
            for p, info in zip(paths, infos):
                yield from frames(p, info, job, attempt)
            yield {"v": 1, "kind": "final", "job": job, "attempt": attempt,
                   "files": infos, "result": result}
