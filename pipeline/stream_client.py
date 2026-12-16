"""RunPod stream transport with local receipts and verified binary reconstruction."""
import argparse
import base64
import json
import logging
import os
from pathlib import Path
import re
import shutil
import time
import uuid

import httpx
from .job_protocol import SCHEMA_VERSION, fingerprint, identifier, validate_glb, validate_manifest, sha256_file
from .runpod_queue_client import RunpodQueueClient, save_receipt
from .stream_protocol import TRANSPORT, DRIVE_TRANSPORT, MAX_INPUT, Receiver, digest

LOG = logging.getLogger(__name__)

class StreamClient(RunpodQueueClient):
    def __init__(self, settings, http_client=None, transport=TRANSPORT):
        super().__init__(settings, None, http_client)
        if transport not in (TRANSPORT, DRIVE_TRANSPORT):
            raise ValueError("Unsupported stream transport")
        self.transport = transport

    def _submit(self, body, receipt, receipt_path):
        self._validate_config()
        if self.transport == DRIVE_TRANSPORT:
            from .drive_store import folder_id, credential_info
            credential_info()
            receipt["drive_folder_id"] = folder_id()
        receipt.update(transport=self.transport, endpoint_id=self.settings.endpoint_id,
                       state="SUBMISSION_UNKNOWN", execution_timeout_ms=self.execution_timeout_ms())
        save_receipt(receipt_path, receipt)
        try:
            response = self._api("POST", "run", json={"input": body, "policy": {
                "executionTimeout": receipt["execution_timeout_ms"], "ttl": 86400000}})
            queue_id = response["id"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", queue_id):
                raise ValueError("Invalid queue ID")
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise RuntimeError("Submission outcome uncertain; reconcile receipt before resubmitting") from exc
        receipt.update(queue_id=queue_id, state=response.get("status", "IN_QUEUE"))
        save_receipt(receipt_path, receipt)
        return receipt

    def submit(self, image, params, receipt_path, name, input_path):
        if Path(image).stat().st_size > MAX_INPUT:
            raise ValueError("Input exceeds 7 MB inline budget; no automatic resizing")
        data = Path(image).read_bytes()
        job = uuid.uuid4().hex
        sha = digest(data)
        body = {"transport": self.transport, "schema_version": SCHEMA_VERSION,
                "client_job_id": job, "input_sha256": sha, "params": params,
                "image_b64": base64.b64encode(data).decode("ascii")}
        receipt = {"schema_version": SCHEMA_VERSION, "client_job_id": job,
                   "input_sha256": sha, "params": params, "request_fingerprint": fingerprint(sha, params),
                   "name": name, "input_path": str(input_path)}
        return self._submit(body, receipt, receipt_path)

    def submit_probe(self, mib, receipt_path):
        if type(mib) is not int or not 1 <= mib <= 200:
            raise ValueError("Probe must be 1-200 MiB")
        job = uuid.uuid4().hex
        return self._submit({"transport": self.transport, "client_job_id": job, "probe_mib": mib},
                            {"schema_version": SCHEMA_VERSION, "client_job_id": job, "probe_mib": mib}, receipt_path)

    def download(self, receipt_path, destination):
        receipt_path = Path(receipt_path)
        receipt = json.loads(receipt_path.read_text())
        job = identifier(receipt["client_job_id"])
        if receipt.get("transport") != self.transport or receipt.get("endpoint_id") != self.settings.endpoint_id:
            raise ValueError("Receipt transport or endpoint mismatch")
        if receipt.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported receipt schema")
        probe = "probe_mib" in receipt
        if not probe and fingerprint(receipt["input_sha256"], receipt["params"]) != receipt["request_fingerprint"]:
            raise ValueError("Receipt fingerprint mismatch")
        directory = receipt_path.parent
        if receipt.get("state") == "LOCAL_VERIFIED":
            saved = directory / ("transport-test.bin" if probe else "mesh.glb")
            if sha256_file(saved) != receipt.get("verified_sha256"):
                raise ValueError("Previously verified output no longer matches")
            return receipt
        queue_id = receipt.get("queue_id", "")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", queue_id):
            raise ValueError("Missing/invalid queue ID; reconcile before resubmission")
        receiver = Receiver(directory, job)
        deadline = time.monotonic() + self.settings.timeout_seconds
        terminal_since = None
        last_state = None
        while True:
            final = receiver.final()
            if final is not None and receiver.ready(final):
                break
            try:
                response = self._api("GET", "stream/" + queue_id)
                if isinstance(response, list):
                    entries, status = response, None
                elif isinstance(response, dict):
                    entries, status = response.get("stream", []), response.get("status")
                else:
                    raise ValueError("Unexpected RunPod stream response")
                if not isinstance(entries, list):
                    raise ValueError("Unexpected RunPod stream entries")
                for item in entries:
                    receiver.accept(item["output"])
                if status is None or not entries:
                    status = self._api("GET", "status/" + queue_id).get("status")
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {404, 429} and exc.response.status_code < 500:
                    raise
                entries, status = [], "UNREACHABLE"
            except httpx.TransportError:
                entries, status = [], "UNREACHABLE"
            if status != last_state:
                LOG.info("Stream job %s: %s", queue_id, status)
                last_state = status
            final = receiver.final()
            if final is not None and receiver.ready(final):
                break
            if status in {"FAILED", "CANCELLED", "TIMED_OUT", "COMPLETED"}:
                terminal_since = terminal_since or time.monotonic()
                if time.monotonic() - terminal_since >= 60:
                    raise RuntimeError(f"Queue {status} without complete verified stream; keep receipt and partial chunks")
            elif status not in {"UNREACHABLE"}:
                terminal_since = None
            if time.monotonic() >= deadline:
                raise TimeoutError("Stream incomplete; resume receipt before retention expires")
            if not entries:
                time.sleep(max(.1, min(self.settings.poll_interval, 2)))
        result = final["result"]
        if self.transport == DRIVE_TRANSPORT and result.get("delivery") == "google_drive":
            from .drive_store import DriveStore, folder_id, validate_delivery, open_service, DOWNLOAD_SOCKET_TIMEOUT
            if folder_id() != receipt.get("drive_folder_id"):
                raise ValueError("Drive folder differs from receipt")
            if final["files"]:
                raise ValueError("Unexpected binary stream for Drive delivery")
            if not probe and result.get("status") == "completed":
                validate_manifest(result, job, receipt["request_fingerprint"])
            rows = validate_delivery(result, receipt["drive_folder_id"], job, final["attempt"], probe)
            # Persist the cloud result before download. No queue resubmission on interruption.
            save_receipt(directory / "manifest.json", result)
            if receipt.get("state") != "DRIVE_READY":
                while True:
                    try:
                        status = self._api("GET", "status/" + queue_id).get("status")
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code != 404:
                            raise
                        # The completed upload manifest was already saved; queue retention may expire.
                        LOG.warning("Queue record unavailable; recovering using verified cloud manifest")
                        break
                    if status == "COMPLETED":
                        break
                    if status in {"FAILED", "CANCELLED", "TIMED_OUT"}:
                        LOG.warning("Queue terminal state %s after upload manifest; recovering artifacts", status)
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Cloud manifest received; resume after queue completion")
                    time.sleep(max(.1, min(self.settings.poll_interval, 2)))
                receipt["state"] = "DRIVE_READY"
                save_receipt(receipt_path, receipt)
            LOG.info("Drive upload finished: %.2f seconds; downloading locally after job completion",
                     result["drive_total_upload_seconds"])
            started = time.monotonic()
            try:
                LOG.info("Drive opening authenticated download connection (socket timeout %ds)", DOWNLOAD_SOCKET_TIMEOUT)
                store = DriveStore(service=open_service(timeout=DOWNLOAD_SOCKET_TIMEOUT))
                for index, row in enumerate(rows, 1):
                    LOG.info("Drive file %d/%d: %s", index, len(rows), row["file"]["name"])
                    store.download(row, directory)
            except Exception as exc:
                # Preserve receipt and final manifest without leaking session URLs.
                from .drive_store import safe_error_details
                raise RuntimeError("Drive download failed (" + safe_error_details(exc) +
                                   "); resume the receipt, do not regenerate") from None
            LOG.info("Drive local download and verification: %.2f seconds", time.monotonic() - started)
        else:
            if self.transport == DRIVE_TRANSPORT:
                LOG.warning("Drive not used; receiving fallback stream (%s)", result.get("drive_error_type", "no artifacts"))
            result = receiver.assemble(final)
        save_receipt(directory / "manifest.json", result)
        if result.get("status") != "completed":
            receipt["state"] = "FAILED"
            save_receipt(receipt_path, receipt)
            raise RuntimeError("Worker generation failed: " + str(result.get("error_type", "unknown")) + "; see local reports")
        if probe:
            output = directory / "transport-test.bin"
            if result.get("probe") is not True or output.stat().st_size != receipt["probe_mib"] * 1024**2:
                raise ValueError("Probe length mismatch")
        else:
            validate_manifest(result, job, receipt["request_fingerprint"])
            output = directory / "mesh.glb"
            if validate_glb(output) != result["artifact"]["bytes"] or sha256_file(output) != result["artifact"]["sha256"]:
                raise ValueError("GLB differs from original manifest")
            if Path(destination).resolve() != output.resolve():
                raise ValueError("Stream destination must be mesh.glb beside receipt")
        receipt.update(state="LOCAL_VERIFIED", verified_sha256=sha256_file(output))
        save_receipt(receipt_path, receipt)
        shutil.rmtree(receiver.parts)
        LOG.info("Verified %s (%d bytes)", output, output.stat().st_size)
        return receipt

def main():
    from .config import Trellis2Settings
    p = argparse.ArgumentParser(description="Probe the real RunPod streaming path without model generation")
    p.add_argument("--endpoint-id", required=True)
    p.add_argument("--api-key", default=os.getenv("RUNPOD_API_KEY"))
    p.add_argument("--probe-mib", type=int, default=100)
    p.add_argument("--transport", choices=[TRANSPORT, DRIVE_TRANSPORT], default=TRANSPORT)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    receipt = a.output_dir / "job-receipt.json"
    transport = json.loads(receipt.read_text())["transport"] if a.resume else a.transport
    c = StreamClient(Trellis2Settings(endpoint_id=a.endpoint_id, api_key=a.api_key), transport=transport)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    start = time.monotonic()
    if not a.resume:
        if receipt.exists():
            raise FileExistsError("Existing receipt; use --resume")
        c.submit_probe(a.probe_mib, receipt)
    c.download(receipt, a.output_dir / "transport-test.bin")
    result = json.loads((a.output_dir / "manifest.json").read_text())
    print("Verified delivery=%s in %.2f seconds (including startup and local download)" %
          (result.get("delivery", "stream"), time.monotonic() - start))
    if transport == DRIVE_TRANSPORT and result.get("delivery") != "google_drive":
        raise SystemExit("Drive benchmark did not pass; fallback succeeded, see manifest.json")

if __name__ == "__main__":
    main()
