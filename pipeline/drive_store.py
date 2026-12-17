"""Authenticated Drive delivery. Credentials stay outside job bodies, receipts and logs."""
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event, Lock

try:
    from .job_protocol import sha256_file
    from .stream_protocol import validate_info, FILES
except ImportError:
    from job_protocol import sha256_file
    from stream_protocol import validate_info, FILES

DRIVE_TRANSPORT = "runpod_queue_drive"
DRIVE_FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"
DRIVE_FULL_SCOPE = "https://www.googleapis.com/auth/drive"
CHUNK_SIZE = 8 * 1024**2
DOWNLOAD_CHUNK_SIZE = 1024**2
DOWNLOAD_SOCKET_TIMEOUT = 30
PARALLEL_MIN_BYTES = 1024**2
DEFAULT_DOWNLOAD_WORKERS = 100
MAX_DOWNLOAD_WORKERS = 1000
DOWNLOAD_REQUESTS_PER_SECOND = 20
LOG = logging.getLogger(__name__)
ID = re.compile(r"[A-Za-z0-9_-]{10,150}")
FIELDS = "id,name,size,sha256Checksum,md5Checksum,parents,trashed"

def valid_id(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("Invalid Drive ID")
    return value

def folder_id():
    return valid_id(os.environ.get("SPATIALA_DRIVE_FOLDER_ID", ""))

def credential_info():
    raw = os.environ.get("SPATIALA_DRIVE_OAUTH_JSON")
    if not raw:
        path = os.environ.get("SPATIALA_DRIVE_CREDENTIALS_FILE")
        if not path:
            raise RuntimeError("Configure Drive OAuth credentials outside the repository")
        raw = Path(path).read_text(encoding="utf-8-sig")
    info = json.loads(raw)
    if not isinstance(info, dict) or not all(info.get(k) for k in ("client_id", "client_secret", "refresh_token")):
        raise ValueError("Invalid authorized-user credential JSON")
    scopes = info.get("scopes", [])
    if not isinstance(scopes, list) or set(scopes) not in ({DRIVE_FILE_SCOPE}, {DRIVE_FULL_SCOPE}):
        raise ValueError("Use an explicit Drive-only OAuth scope")
    # Never accept a token URI supplied by arbitrary credential data.
    return {k: info[k] for k in ("client_id", "client_secret", "refresh_token", "scopes")}

def drive_credentials():
    from google.oauth2.credentials import Credentials
    info = credential_info()
    return Credentials(token=None, refresh_token=info["refresh_token"],
                              token_uri="https://oauth2.googleapis.com/token",
                              client_id=info["client_id"], client_secret=info["client_secret"],
                              scopes=info["scopes"])

def open_service(timeout=None):
    from googleapiclient.discovery import build
    credentials = drive_credentials()
    if timeout is not None:
        import httplib2
        from google_auth_httplib2 import AuthorizedHttp
        http = AuthorizedHttp(credentials, http=httplib2.Http(timeout=timeout))
        return build("drive", "v3", http=http, cache_discovery=False)
    return build("drive", "v3", credentials=credentials, cache_discovery=False)

def check_folder(service, folder):
    meta = service.files().get(fileId=valid_id(folder), fields="id,mimeType,trashed,capabilities(canAddChildren)",
                               supportsAllDrives=True).execute(num_retries=2)
    if (meta.get("id") != folder or meta.get("trashed") or
            meta.get("mimeType") != "application/vnd.google-apps.folder" or
            not meta.get("capabilities", {}).get("canAddChildren")):
        raise ValueError("OAuth identity cannot upload into configured Drive folder")

def verify_remote(meta, folder, name, size, sha, md5=None):
    file_id = valid_id(meta.get("id"))
    if (meta.get("trashed") or meta.get("name") != name or folder not in meta.get("parents", [])
            or str(meta.get("size")) != str(size)):
        raise ValueError("Drive metadata identity or size mismatch")
    if meta.get("sha256Checksum"):
        if meta["sha256Checksum"] != sha:
            raise ValueError("Drive SHA-256 mismatch")
    elif md5 is None or meta.get("md5Checksum") != md5:
        raise ValueError("Drive did not confirm file checksum")
    return file_id

def md5_file(path):
    h = hashlib.md5(usedforsecurity=False)
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            h.update(b)
    return h.hexdigest()

def download_workers():
    value = os.environ.get("SPATIALA_DRIVE_DOWNLOAD_WORKERS", "auto").strip().lower()
    # Auto scales by file size up to a conservative default; opt in to higher caps.
    workers = int(os.environ.get("SPATIALA_DRIVE_DOWNLOAD_MAX_WORKERS", str(DEFAULT_DOWNLOAD_WORKERS))
                  if value == "auto" else value)
    if not 1 <= workers <= MAX_DOWNLOAD_WORKERS:
        raise ValueError(f"Drive download workers must be 1-{MAX_DOWNLOAD_WORKERS}")
    return workers

class DownloadAuth:
    """Share one token refresh across the file's independent HTTP sessions."""
    def __init__(self):
        self.lock = Lock()
        self.credentials = None

    def __call__(self, request):
        from google.auth.transport.requests import Request
        from requests import Session
        with self.lock:
            if self.credentials is None:
                self.credentials = drive_credentials()
            with Session() as session:
                transport = Request(session=session)
                def bounded_request(*args, **kwargs):
                    kwargs["timeout"] = DOWNLOAD_SOCKET_TIMEOUT
                    return transport(*args, **kwargs)
                headers = {}
                self.credentials.before_request(bounded_request, request.method, request.url, headers)
            request.headers.update(headers)
        return request

def open_download_session(auth):
    from requests import Session
    session = Session()
    session.auth = auth
    return session

def safe_error_details(exc):
    """Report exception types and numeric OS/status codes, never URLs or credentials."""
    parts, seen, pending = [], set(), [exc]
    while pending and len(seen) < 12:
        error = pending.pop(0)
        if not isinstance(error, BaseException) or id(error) in seen:
            continue
        seen.add(id(error))
        fields = [type(error).__name__]
        for key in ("errno", "winerror"):
            value = getattr(error, key, None)
            if type(value) is int:
                fields.append(f"{key}={value}")
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        if type(status) is int:
            fields.append(f"HTTP={status}")
        parts.append(" ".join(fields))
        pending.extend((error.__cause__, error.__context__))
        pending.extend(x for x in error.args if isinstance(x, BaseException))
        pending.append(getattr(error, "reason", None))
    return " -> ".join(parts)


def requests_download_metadata(fid):
    url = "https://www.googleapis.com/drive/v3/files/" + valid_id(fid)
    with open_download_session(DownloadAuth()) as session:
        for attempt in range(3):
            try:
                with session.get(url, params={"fields": FIELDS, "supportsAllDrives": "true"},
                                 timeout=(15, DOWNLOAD_SOCKET_TIMEOUT)) as response:
                    if response.status_code in (403, 429):
                        raise RuntimeError(f"Drive metadata HTTP {response.status_code}")
                    if 500 <= response.status_code <= 599:
                        raise OSError("Transient Drive metadata HTTP status")
                    if response.status_code != 200:
                        raise RuntimeError(f"Drive metadata HTTP {response.status_code}")
                    return response.json()
            except OSError as error:
                LOG.warning("Drive requests metadata attempt %d/3: %s", attempt + 1, safe_error_details(error))
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    raise AssertionError("Unreachable metadata retry")


def requests_download_small(fid, partial, total):
    url = "https://www.googleapis.com/drive/v3/files/" + valid_id(fid)
    with open_download_session(DownloadAuth()) as session:
        for attempt in range(3):
            try:
                with session.get(url, params={"alt": "media", "supportsAllDrives": "true"},
                                 headers={"Accept-Encoding": "identity"}, stream=True,
                                 timeout=(15, DOWNLOAD_SOCKET_TIMEOUT)) as response:
                    if response.status_code in (403, 429):
                        raise RuntimeError(f"Drive media HTTP {response.status_code}")
                    if 500 <= response.status_code <= 599:
                        raise OSError("Transient Drive media HTTP status")
                    if response.status_code != 200:
                        raise RuntimeError(f"Drive media HTTP {response.status_code}")
                    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise ValueError("Drive media unexpectedly encoded")
                    received = 0
                    with Path(partial).open("wb") as f:
                        for block in response.iter_content(chunk_size=256 * 1024):
                            received += len(block)
                            if received > total:
                                raise ValueError("Drive media exceeded expected length")
                            f.write(block)
                        if received != total:
                            raise OSError("Drive media response ended early")
                        f.flush()
                        os.fsync(f.fileno())
                    return
            except OSError as error:
                LOG.warning("Drive requests media attempt %d/3: %s", attempt + 1, safe_error_details(error))
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)


def download_spans(total, workers):
    if total <= 0 or not 1 <= workers <= MAX_DOWNLOAD_WORKERS:
        raise ValueError("Invalid range download parameters")
    workers = min(workers, max(1, total // PARALLEL_MIN_BYTES))
    return [(total * i // workers, total * (i + 1) // workers - 1)
            for i in range(workers)]

def download_ranges(fid, partial, total, workers):
    """Stream disjoint ranges into a private temporary file; retry at the written offset."""
    fid = valid_id(fid)
    spans = download_spans(total, workers)
    workers = len(spans)
    partial = Path(partial)
    with partial.open("wb") as f:
        f.truncate(total)
    url = "https://www.googleapis.com/drive/v3/files/" + fid
    lock, stop = Lock(), Event()
    auth = DownloadAuth()
    request_lock = Lock()
    next_request = time.monotonic()

    def pace_request():
        nonlocal next_request
        with request_lock:
            now = time.monotonic()
            scheduled = max(now, next_request)
            next_request = scheduled + 1 / DOWNLOAD_REQUESTS_PER_SECOND
        if stop.wait(max(0, scheduled - time.monotonic())):
            raise RuntimeError("Range transfer cancelled")

    started = last_time = time.monotonic()
    received = last_bytes = 0
    LOG.info("Drive downloading %s: 0.00 / %.2f MiB (0.0%%) | %d connection(s)",
             partial.name, total / 1024**2, workers)

    def progress(n):
        nonlocal received, last_time, last_bytes
        with lock:
            received += n
            now = time.monotonic()
            if received == total or received - last_bytes >= 1024**2 or now - last_time >= 2:
                speed = received / max(now - started, .001)
                LOG.info("Drive downloading %s: %.2f / %.2f MiB (%.1f%%) | %.2f MiB/s | ETA %.0fs",
                         partial.name, received / 1024**2, total / 1024**2,
                         100 * received / total, speed / 1024**2,
                         (total - received) / speed)
                last_time, last_bytes = now, received

    def fetch(span):
        pos, end = span
        failures = 0
        with open_download_session(auth) as session, partial.open("r+b", buffering=0) as out:
            while pos <= end:
                if stop.is_set():
                    raise RuntimeError("Range transfer cancelled")
                try:
                    pace_request()
                    with session.get(url, params={"alt": "media", "supportsAllDrives": "true"},
                                     headers={"Range": f"bytes={pos}-{end}", "Accept-Encoding": "identity"},
                                     stream=True, timeout=(15, DOWNLOAD_SOCKET_TIMEOUT)) as response:
                        if response.status_code in (403, 429):
                            stop.set()
                            raise RuntimeError(f"Drive HTTP {response.status_code}: transfer stopped; "
                                               "check quota/permissions and retry later with fewer connections")
                        if 500 <= response.status_code <= 599:
                            raise OSError("Transient Drive HTTP status")
                        if response.status_code != 206:
                            raise ValueError(f"Drive range request returned HTTP {response.status_code}")
                        expected = f"bytes {pos}-{end}/{total}"
                        if response.headers.get("Content-Range") != expected:
                            raise ValueError("Drive Content-Range mismatch")
                        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                            raise ValueError("Drive range response unexpectedly encoded")
                        for data in response.iter_content(chunk_size=256 * 1024):
                            if stop.is_set():
                                raise RuntimeError("Range transfer cancelled")
                            if not data:
                                continue
                            if len(data) > end - pos + 1:
                                raise ValueError("Drive range response exceeded expected length")
                            out.seek(pos)
                            if out.write(data) != len(data):
                                raise ValueError("Incomplete local range write")
                            pos += len(data)
                            progress(len(data))
                        if pos <= end:
                            raise OSError("Drive range response ended early")
                except OSError as exc:
                    if pos > end:
                        return
                    failures += 1
                    if failures >= 3:
                        raise RuntimeError("Drive range retries exhausted (" + type(exc).__name__ + ")") from None
                    LOG.warning("Drive range retry %d/2 at byte %d (%s)", failures, pos, type(exc).__name__)
                    if stop.wait(2 ** (failures - 1) + random.random()):
                        raise RuntimeError("Range transfer cancelled")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(fetch, span) for span in spans]
        try:
            for future in as_completed(pending):
                future.result()
        except BaseException:
            stop.set()
            for future in pending:
                future.cancel()
            raise
    if received != total:
        raise ValueError("Drive range transfer length mismatch")
    with partial.open("r+b") as f:
        os.fsync(f.fileno())

class DriveStore:
    def __init__(self, service=None, folder=None):
        self.folder = valid_id(folder) if folder is not None else folder_id()
        self.service = service if service is not None else open_service()

    def upload(self, path, remote_name, info):
        from googleapiclient.http import MediaFileUpload
        path = Path(path)
        if path.stat().st_size != info["bytes"]:
            raise ValueError("Upload source length changed")
        md5 = md5_file(path)
        # The server creates a resumable session and retries transient failures.
        media = MediaFileUpload(str(path), mimetype="application/octet-stream",
                                chunksize=CHUNK_SIZE, resumable=True)
        try:
            req = self.service.files().create(body={"name": remote_name, "parents": [self.folder]},
                                               media_body=media, fields=FIELDS, supportsAllDrives=True)
            started = time.monotonic()
            response = None
            while response is None:
                if time.monotonic() - started > 600:
                    raise TimeoutError("Drive upload deadline exceeded")
                _, response = req.next_chunk(num_retries=3)
            seconds = time.monotonic() - started
            file_id = verify_remote(response, self.folder, remote_name, info["bytes"], info["sha256"], md5)
            return {"file": info, "id": file_id, "remote_name": remote_name, "md5": md5,
                    "upload_seconds": seconds}
        finally:
            media.stream().close()

    def download(self, row, directory):
        info = validate_info(row["file"])
        fid = valid_id(row["id"])
        path = Path(directory) / info["name"]
        if path.is_file() and path.stat().st_size == info["bytes"] and sha256_file(path) == info["sha256"]:
            LOG.info("Drive already verified: %s (%d bytes)", path.name, info["bytes"])
            return path
        LOG.info("Drive checking metadata: %s (%0.2f MiB)", path.name, info["bytes"] / 1024**2)
        requests_only = os.getenv("SPATIALA_DRIVE_DOWNLOAD_HTTP", "auto")
        if requests_only not in ("auto", "requests", "httplib2"):
            raise ValueError("SPATIALA_DRIVE_DOWNLOAD_HTTP must be auto, requests or httplib2")
        use_requests = requests_only == "requests"
        if not use_requests:
            try:
                meta = self.service.files().get(fileId=fid, fields=FIELDS, supportsAllDrives=True).execute(num_retries=3)
            except OSError as error:
                LOG.warning("Drive httplib2 metadata failure: %s", safe_error_details(error))
                if requests_only == "httplib2":
                    raise
                use_requests = True
        if use_requests:
            LOG.info("Drive verifying remote metadata via requests")
            meta = requests_download_metadata(fid)
        if verify_remote(meta, self.folder, row["remote_name"], info["bytes"], info["sha256"], row["md5"]) != fid:
            raise ValueError("Drive metadata returned a different file ID")
        partial = path.with_name("." + path.name + ".drive-partial")
        try:
            if info["bytes"] >= PARALLEL_MIN_BYTES:
                download_ranges(fid, partial, info["bytes"], download_workers())
            elif use_requests:
                requests_download_small(fid, partial, info["bytes"])
            else:
                from googleapiclient.http import MediaIoBaseDownload
                with partial.open("wb") as f:
                    req = self.service.files().get_media(fileId=fid, supportsAllDrives=True)
                    downloader = MediaIoBaseDownload(f, req, chunksize=DOWNLOAD_CHUNK_SIZE)
                    done = False
                    started = time.monotonic()
                    total = info["bytes"]
                    LOG.info("Drive downloading %s: 0.00 / %.2f MiB (0.0%%); waiting for first chunk", path.name, total / 1024**2)
                    while not done:
                        previous = f.tell()
                        _, done = downloader.next_chunk(num_retries=2)
                        received = f.tell()
                        if received > total or (received <= previous and not done):
                            raise ValueError("Drive download returned invalid byte progress")
                        elapsed = max(time.monotonic() - started, .001)
                        speed = received / elapsed
                        eta = max(0, total - received) / speed if speed else 0
                        LOG.info("Drive downloading %s: %.2f / %.2f MiB (%.1f%%) | %.2f MiB/s | ETA %.0fs",
                                 path.name, received / 1024**2, total / 1024**2,
                                 100 * received / total if total else 100, speed / 1024**2, eta)
                    f.flush()
                    os.fsync(f.fileno())
            LOG.info("Drive verifying SHA-256: %s", path.name)
            if partial.stat().st_size != info["bytes"] or sha256_file(partial) != info["sha256"]:
                raise ValueError("Downloaded Drive artifact failed SHA-256 verification")
            os.replace(partial, path)
            LOG.info("Drive verified: %s (%d bytes)", path.name, info["bytes"])
        finally:
            partial.unlink(missing_ok=True)
        return path

def validate_delivery(result, folder, job, attempt, probe=False):
    if result.get("delivery") != "google_drive" or result.get("drive_folder_id") != folder:
        raise ValueError("Unexpected Drive destination")
    rows = result.get("drive_files")
    if not isinstance(rows, list) or not 1 <= len(rows) <= len(FILES):
        raise ValueError("Invalid Drive file list")
    names, ids = set(), set()
    for row in rows:
        info = validate_info(row["file"])
        fid = valid_id(row["id"])
        if (info["name"] in names or fid in ids or
                row["remote_name"] != f"{job}-{attempt}-{info['name']}" or
                not re.fullmatch(r"[a-f0-9]{32}", str(row.get("md5", "")))):
            raise ValueError("Invalid Drive artifact identity")
        names.add(info["name"])
        ids.add(fid)
    if probe and names != {"transport-test.bin"}:
        raise ValueError("Unexpected probe artifacts")
    if not probe and result.get("status") == "completed":
        if "mesh.glb" not in names or "transport-test.bin" in names:
            raise ValueError("Missing GLB")
        mesh = next(r["file"] for r in rows if r["file"]["name"] == "mesh.glb")
        if any(mesh[k] != result["artifact"][k] for k in ("bytes", "sha256")):
            raise ValueError("Drive GLB differs from generation manifest")
    return rows

def publish_drive(paths, infos, result, directory, job, attempt, store=None):
    """Upload every artifact, then a durable JSON manifest. No credential values returned."""
    store = store if store is not None else DriveStore()
    check_folder(store.service, store.folder)
    started = time.monotonic()
    rows = [store.upload(p, f"{job}-{attempt}-{info['name']}", info)
            for p, info in zip(paths, infos)]
    if not rows:
        raise ValueError("No artifacts to publish")
    completed = {**result, "delivery": "google_drive", "drive_folder_id": store.folder,
                 "drive_files": rows, "drive_artifact_upload_seconds": time.monotonic() - started}
    manifest = Path(directory) / "drive-manifest.json"
    manifest.write_text(json.dumps(completed, sort_keys=True, allow_nan=False), encoding="utf-8")
    info = {"name": manifest.name, "bytes": manifest.stat().st_size, "sha256": sha256_file(manifest)}
    # Manifest is a cloud recovery record; the client receives the same metadata via RunPod.
    uploaded_manifest = store.upload(manifest, f"{job}-{attempt}-manifest.json", info)
    return {**completed, "drive_manifest": uploaded_manifest,
            "drive_total_upload_seconds": time.monotonic() - started}
