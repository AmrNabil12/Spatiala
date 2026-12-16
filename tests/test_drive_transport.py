"""CPU contract tests: cloud-first delivery, fallback and terminal-before-download."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace, ModuleType
import unittest
import uuid
from unittest.mock import patch, Mock

from pipeline.drive_store import verify_remote, validate_delivery, publish_drive, DriveStore, DOWNLOAD_CHUNK_SIZE, DOWNLOAD_SOCKET_TIMEOUT, download_ranges, download_workers, download_spans
from pipeline.stream_protocol import DRIVE_TRANSPORT, file_info
from pipeline.stream_client import StreamClient
from pipeline.runpod_queue_client import save_receipt
from runpod.stream_worker import StreamWorker

FOLDER = "testFolder12345"
FID = "testFile12345"

class DriveTests(unittest.TestCase):
    def test_checksum_and_parent(self):
        meta = {"id": FID, "name": "x", "parents": [FOLDER], "size": "3", "sha256Checksum": "a"*64}
        self.assertEqual(verify_remote(meta, FOLDER, "x", 3, "a"*64), FID)
        for bad in ({**meta, "sha256Checksum": "b"*64}, {**meta, "parents": ["wrong"]},
                    {**meta, "size": "4"}):
            with self.assertRaises(ValueError):
                verify_remote(bad, FOLDER, "x", 3, "a"*64)

    def test_download_progress_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            p = source / "transport-test.bin"
            p.write_bytes(b"abcdef")
            info = file_info(p)
            service = Mock()
            service.files().get().execute.return_value = {
                "id": FID, "name": "remote", "parents": [FOLDER],
                "size": "6", "sha256Checksum": info["sha256"]}
            row = {"file": info, "id": FID, "remote_name": "remote", "md5": "a"*32}
            class Download:
                def __init__(self, f, req, chunksize):
                    self.f = f
                    assert chunksize == DOWNLOAD_CHUNK_SIZE
                def next_chunk(self, num_retries):
                    assert num_retries == 2
                    self.f.write(b"abc" if self.f.tell() == 0 else b"def")
                    return None, self.f.tell() == 6
            package = ModuleType("googleapiclient")
            package.__path__ = []
            media = ModuleType("googleapiclient.http")
            media.MediaIoBaseDownload = Download
            with patch.dict(sys.modules, {"googleapiclient": package, "googleapiclient.http": media}):
                with self.assertLogs("pipeline.drive_store", level="INFO") as logs:
                    result = DriveStore(service=service, folder=FOLDER).download(row, root)
                self.assertEqual(result.read_bytes(), b"abcdef")
                self.assertTrue(any("50.0%" in line for line in logs.output))
                self.assertTrue(any("100.0%" in line for line in logs.output))
                self.assertTrue(any("Drive verified" in line for line in logs.output))
                self.assertFalse((root / ".transport-test.bin.drive-partial").exists())

    def test_metadata_oserror_fallback_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            p = source / "transport-test.bin"
            p.write_bytes(b"abcdef")
            info = file_info(p)
            service = Mock()
            service.files().get().execute.side_effect = OSError(10054, "private URL")
            row = {"file": info, "id": FID, "remote_name": "remote", "md5": "a"*32}
            meta = {"id": FID, "name": "remote", "parents": [FOLDER],
                    "size": "6", "sha256Checksum": info["sha256"]}
            def small(fid, partial, total):
                self.assertEqual(fid, FID)
                self.assertEqual(total, 6)
                partial.write_bytes(b"abcdef")
            with patch.dict(os.environ, {"SPATIALA_DRIVE_DOWNLOAD_HTTP": "auto"}), \
                    patch("pipeline.drive_store.requests_download_metadata", return_value=meta) as metadata, \
                    patch("pipeline.drive_store.requests_download_small", side_effect=small):
                with self.assertLogs("pipeline.drive_store", level="INFO") as logs:
                    result = DriveStore(service=service, folder=FOLDER).download(row, root)
                self.assertEqual(result.read_bytes(), b"abcdef")
                metadata.assert_called_once_with(FID)
                self.assertIn("errno=10054", "\n".join(logs.output))
                self.assertNotIn("private URL", "\n".join(logs.output))

    def test_download_worker_limit_and_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(download_workers(), 100)
        with patch.dict(os.environ, {"SPATIALA_DRIVE_DOWNLOAD_WORKERS": "1000"}):
            self.assertEqual(download_workers(), 1000)
        with patch.dict(os.environ, {"SPATIALA_DRIVE_DOWNLOAD_WORKERS": "auto", "SPATIALA_DRIVE_DOWNLOAD_MAX_WORKERS": "1000"}):
            self.assertEqual(download_workers(), 1000)
        with patch.dict(os.environ, {"SPATIALA_DRIVE_DOWNLOAD_WORKERS": "1001"}):
            with self.assertRaisesRegex(ValueError, "1-1000"):
                download_workers()

    def test_real_probe_uses_twenty_ranges(self):
        total = 100 * 1024**2
        spans = download_spans(total, 20)
        self.assertEqual(len(spans), 20)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], total - 1)
        self.assertTrue(all(end - start + 1 == 5 * 1024**2 for start, end in spans))
        self.assertTrue(all(a[1] + 1 == b[0] for a, b in zip(spans, spans[1:])))
        self.assertEqual(len(download_spans(16 * 1024**2, 20)), 16)

    def test_real_probe_uses_fifty_ranges(self):
        total = 100 * 1024**2
        spans = download_spans(total, 50)
        self.assertEqual(len(spans), 50)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], total - 1)
        self.assertTrue(all(end - start + 1 == 2 * 1024**2 for start, end in spans))
        self.assertTrue(all(a[1] + 1 == b[0] for a, b in zip(spans, spans[1:])))
        self.assertEqual(len(download_spans(16 * 1024**2, 50)), 16)

    def test_real_probe_uses_hundred_ranges(self):
        total = 100 * 1024**2
        spans = download_spans(total, 100)
        self.assertEqual(len(spans), 100)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], total - 1)
        self.assertTrue(all(end - start + 1 == 1024**2 for start, end in spans))
        self.assertTrue(all(a[1] + 1 == b[0] for a, b in zip(spans, spans[1:])))
        self.assertEqual(len(download_spans(16 * 1024**2, 100)), 16)

    def test_size_proportional_ceiling(self):
        mib = 1024**2
        for size, expected in [(mib // 2, 1), (10*mib, 10), (100*mib, 100),
                               (500*mib, 500), (1000*mib, 1000), (2048*mib, 1000)]:
            spans = download_spans(size, 1000)
            self.assertEqual(len(spans), expected)
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][1], size - 1)
            self.assertTrue(all(a[1] + 1 == b[0] for a, b in zip(spans, spans[1:])))

    def test_rate_limit_stops_without_retry(self):
        response = Mock()
        response.status_code = 429
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        session = Mock()
        session.__enter__ = Mock(return_value=session)
        session.__exit__ = Mock(return_value=False)
        session.get.return_value = response
        with tempfile.TemporaryDirectory() as tmp:
            with patch("pipeline.drive_store.open_download_session", return_value=session):
                with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                    download_ranges(FID, Path(tmp) / "partial", 4, 1)
        self.assertEqual(session.get.call_count, 1)

    def test_hundred_parallel_ranges(self):
        data = b"0123456789abcdefghij" * 10
        requested = []
        class Response:
            status_code = 206
            def __init__(self, start, end):
                self.start, self.end = start, end
                self.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)}"}
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def iter_content(self, chunk_size):
                yield data[self.start:self.end + 1]
        class Session:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def get(self, url, **kwargs):
                start, end = map(int, kwargs["headers"]["Range"].removeprefix("bytes=").split("-"))
                requested.append((start, end))
                return Response(start, end)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial"
            with patch("pipeline.drive_store.PARALLEL_MIN_BYTES", 2), patch("pipeline.drive_store.open_download_session", side_effect=lambda auth: Session()):
                download_ranges(FID, path, len(data), 100)
            self.assertEqual(path.read_bytes(), data)
            self.assertCountEqual(requested, [(i, i + 1) for i in range(0, len(data), 2)])

    def test_parallel_ranges_retry_exact_offset(self):
        data = b"abcdefghijklmnoq"
        requests = []
        failed = set()
        class Response:
            status_code = 206
            def __init__(self, start, end):
                self.start, self.end = start, end
                self.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)}"}
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def iter_content(self, chunk_size):
                if self.start == 0 and 0 not in failed:
                    failed.add(0)
                    yield data[:2]
                    raise OSError("simulated connection loss")
                yield data[self.start:self.end + 1]
        class Session:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def get(self, url, **kwargs):
                start, end = map(int, kwargs["headers"]["Range"].removeprefix("bytes=").split("-"))
                requests.append((start, end))
                return Response(start, end)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial"
            with patch("pipeline.drive_store.PARALLEL_MIN_BYTES", 4), patch("pipeline.drive_store.open_download_session", side_effect=lambda auth: Session()):
                download_ranges(FID, path, len(data), 4)
            self.assertEqual(path.read_bytes(), data)
            self.assertCountEqual(requests, [(0, 3), (2, 3), (4, 7), (8, 11), (12, 15)])

    def test_parallel_rejects_wrong_content_range(self):
        response = Mock()
        response.status_code = 206
        response.headers = {"Content-Range": "bytes 1-3/4"}
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        session = Mock()
        session.__enter__ = Mock(return_value=session)
        session.__exit__ = Mock(return_value=False)
        session.get.return_value = response
        with tempfile.TemporaryDirectory() as tmp:
            with patch("pipeline.drive_store.open_download_session", return_value=session):
                with self.assertRaisesRegex(ValueError, "Content-Range mismatch"):
                    download_ranges(FID, Path(tmp) / "partial", 4, 1)

    def test_probe_upload_manifest_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "transport-test.bin"
            p.write_bytes(b"abc")
            job, attempt = uuid.uuid4().hex, uuid.uuid4().hex
            store = Mock()
            store.folder = FOLDER
            store.service.files().get().execute.return_value = {
                "id": FOLDER, "mimeType": "application/vnd.google-apps.folder",
                "capabilities": {"canAddChildren": True}}
            def upload(path, name, info):
                return {"id": FID if path == p else "manifest123456", "file": info,
                        "remote_name": name, "md5": "a"*32, "upload_seconds": 1}
            store.upload.side_effect = upload
            result = publish_drive([p], [file_info(p)], {"status": "completed", "probe": True},
                                   root, job, attempt, store)
            self.assertEqual(len(validate_delivery(result, FOLDER, job, attempt, True)), 1)
            self.assertEqual(store.upload.call_count, 2)
            self.assertTrue(store.upload.call_args.args[1].endswith("-manifest.json"))
            self.assertEqual(result["delivery"], "google_drive")

    def test_worker_and_client_cloud_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = uuid.uuid4().hex
            settings = SimpleNamespace(endpoint_id="testendpoint", timeout_seconds=10,
                                       poll_interval=.05, api_key="test-only")
            c = StreamClient(settings, transport=DRIVE_TRANSPORT)
            receipt = root / "job-receipt.json"
            save_receipt(receipt, {"schema_version": 1, "client_job_id": job,
                "probe_mib": 1, "transport": DRIVE_TRANSPORT, "endpoint_id": settings.endpoint_id,
                "queue_id": "testqueue", "state": "IN_QUEUE", "drive_folder_id": FOLDER})
            captured = {}
            def publish(paths, infos, result, directory, jid, attempt):
                captured["bytes"] = paths[0].read_bytes()
                return {**result, "delivery": "google_drive", "drive_folder_id": FOLDER,
                        "drive_total_upload_seconds": 1.0,
                        "drive_files": [{"id": FID, "file": infos[0], "md5": "a"*32,
                                         "remote_name": f"{jid}-{attempt}-transport-test.bin"}]}
            with patch.dict(os.environ, {"SPATIALA_TRANSPORT": DRIVE_TRANSPORT,
                                         "SPATIALA_STREAM_WORKDIR": str(root),
                                         "SPATIALA_DRIVE_FOLDER_ID": FOLDER}):
                with patch("pipeline.drive_store.publish_drive", side_effect=publish):
                    frames = list(StreamWorker()({"input": {"transport": DRIVE_TRANSPORT,
                                         "client_job_id": job, "probe_mib": 1}}))
                self.assertEqual(len(frames), 1)
                self.assertEqual(frames[0]["files"], [])
                order = []
                def api(method, route):
                    order.append(route)
                    if route.startswith("stream/"):
                        return {"status": "IN_PROGRESS", "stream": [{"output": frames[0]}]}
                    return {"status": "COMPLETED"}
                def download(row, directory):
                    order.append("download")
                    (directory / row["file"]["name"]).write_bytes(captured["bytes"])
                with patch.object(c, "_api", side_effect=api), patch("pipeline.drive_store.open_service") as service, patch("pipeline.drive_store.DriveStore") as store:
                    store.return_value.download.side_effect = download
                    result = c.download(receipt, root / "transport-test.bin")
                    service.assert_called_once_with(timeout=DOWNLOAD_SOCKET_TIMEOUT)
                self.assertEqual(order, ["stream/testqueue", "status/testqueue", "download"])
                self.assertEqual(result["state"], "LOCAL_VERIFIED")
                self.assertEqual((root / "transport-test.bin").read_bytes(), captured["bytes"])
                with patch("pipeline.drive_store.publish_drive", side_effect=RuntimeError("secret")):
                    fallback = list(StreamWorker()({"input": {"transport": DRIVE_TRANSPORT,
                                         "client_job_id": job, "probe_mib": 1}}))
                self.assertGreater(len(fallback), 1)
                self.assertEqual(fallback[-1]["result"]["delivery"], "stream_fallback")
                self.assertNotIn("secret", json.dumps(fallback[-1]))

if __name__ == "__main__":
    unittest.main()
