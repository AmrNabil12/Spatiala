"""Read-only collection of completed job performance evidence; no GPU submissions.

Run from repository root: python -m tools.collect_performance_baseline
"""
import argparse
import json
from pathlib import Path
import sys
import zipfile

from pipeline.config import OUTPUT_DIR, Trellis2Settings, resolve_queue
from pipeline.job_protocol import fingerprint, identifier, requires_high_capacity, validate_manifest
from pipeline.volume_store import VolumeStore
from pipeline.runpod_queue_client import RunpodQueueClient

MAX_LOG_BYTES = 64 * 1024 * 1024


def select_receipts(paths, per_tier):
    selected = []
    counts = {24: 0, 48: 0}
    seen = set()
    for path in paths:
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
            job = identifier(receipt["client_job_id"])
            params = receipt["params"]
            tier = 48 if requires_high_capacity(params["pipeline_type"], params["texture_size"]) else 24
            if receipt.get("state") != "LOCAL_VERIFIED" or job in seen or counts[tier] >= per_tier:
                continue
            if fingerprint(receipt["input_sha256"], params) != receipt["request_fingerprint"]:
                raise ValueError("Receipt fingerprint mismatch")
            seen.add(job)
            counts[tier] += 1
            selected.append((tier, receipt))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print("Skipped invalid receipt:", path.name, type(exc).__name__, file=sys.stderr)
    return selected


def fetch_log(store, key):
    response = store.client.get_object(Bucket=store.bucket, Key=key)
    with response["Body"] as body:
        if response.get("ContentLength", 0) > MAX_LOG_BYTES:
            raise ValueError("Log exceeds collection limit")
        data = body.read(MAX_LOG_BYTES + 1)
    if len(data) > MAX_LOG_BYTES:
        raise ValueError("Log exceeds collection limit")
    return data


def collect(args, store, settings):
    paths = sorted(Path(args.root).rglob("job-receipt.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    selected = select_receipts(paths, args.per_tier)
    if not selected:
        raise SystemExit("No locally verified job receipts found. Use --root for your output directory.")
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    index = []
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for tier, receipt in selected:
            job = receipt["client_job_id"]
            root = f"{tier}GB/{job}/"
            row = {"tier": tier, "job_id": job, "params": receipt["params"], "warnings": []}
            index.append(row)
            try:
                manifest = store.json(f"queue-jobs/{job}/manifest.json")
                if manifest is None:
                    raise ValueError("Completion manifest no longer exists")
                validate_manifest(manifest, job, receipt["request_fingerprint"])
            except Exception as exc:
                row["warnings"].append("Manifest unavailable or invalid: " + type(exc).__name__)
                continue
            safe_receipt = {key: receipt[key] for key in ("schema_version", "client_job_id",
                "input_sha256", "params", "request_fingerprint", "endpoint_id") if key in receipt}
            archive.writestr(root + "receipt.json", json.dumps(safe_receipt, indent=2))
            archive.writestr(root + "manifest.json", json.dumps(manifest, indent=2))
            row.update(revision=manifest.get("revision"), seconds=manifest.get("seconds"),
                       decoded_resolution=manifest.get("decoded_resolution"))
            prefix = f"queue-jobs/{job}/attempts/{manifest['attempt_id']}/"
            keys = [("device-memory.json", prefix + "device-memory.json"),
                    ("performance-timing.json", prefix + "performance-timing.json")]
            profile = manifest.get("profile_prefix")
            if profile:
                keys += [(name, profile + name) for name in ("events.jsonl", "nvidia-smi-before.txt")]
            else:
                row["warnings"].append("Detailed memory profile not available")
            for name, key in keys:
                try:
                    archive.writestr(root + name, fetch_log(store, key))
                except Exception as exc:
                    row["warnings"].append(name + " unavailable: " + type(exc).__name__)
            if args.queue_status and receipt.get("queue_id"):
                try:
                    route = resolve_queue(settings, receipt["params"]["pipeline_type"],
                                          receipt["params"]["texture_size"])
                    if route.endpoint_id != receipt["endpoint_id"]:
                        raise ValueError("Configured route differs from receipt")
                    import re
                    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", receipt["queue_id"]):
                        raise ValueError("Invalid queue ID")
                    status = RunpodQueueClient(route, store)._api("GET", "status/" + receipt["queue_id"])
                    archive.writestr(root + "queue-timing.json", json.dumps({
                        k: status[k] for k in ("status", "delayTime", "executionTime") if k in status
                    }, indent=2))
                except Exception as exc:
                    row["warnings"].append("Queue timing unavailable: " + type(exc).__name__)
        archive.writestr("index.json", json.dumps(index, indent=2))
    print(json.dumps(index, indent=2))
    print("Evidence ZIP:", dest.resolve())
    return 0 if any("seconds" in row for row in index) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--per-tier", type=int, default=2)
    parser.add_argument("--out", default="performance-baseline.zip")
    parser.add_argument("--queue-status", action="store_true",
                        help="Also read available timing from RunPod's status API")
    args = parser.parse_args()
    if args.per_tier < 1:
        parser.error("--per-tier must be positive")
    settings = Trellis2Settings()
    return collect(args, VolumeStore(settings), settings)


if __name__ == "__main__":
    raise SystemExit(main())
