"""CPU contract tests: cloud-first delivery, fallback and terminal-before-download."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import uuid
from unittest.mock import patch, Mock

from pipeline.drive_store import verify_remote, validate_delivery, publish_drive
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
                with patch.object(c, "_api", side_effect=api), patch("pipeline.drive_store.DriveStore") as store:
                    store.return_value.download.side_effect = download
                    result = c.download(receipt, root / "transport-test.bin")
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
