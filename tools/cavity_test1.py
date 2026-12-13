"""Local calibration, isolated deployment and single-receipt replay for GPU Test 1."""
import argparse
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import zipfile

import httpx
import numpy as np

from pipeline.config import Trellis2Settings
from pipeline.job_protocol import fingerprint, sha256_file, validate_glb, validate_manifest
from pipeline.runpod_queue_client import RunpodQueueClient, save_receipt
from pipeline.volume_store import VolumeStore
from runpod.cavity_depth import BUDGET, Config, CavityTrace, DepthRaster
from runpod.server import GenerationParams

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"output/20261213_001428/00_motherboard"
OUT = ROOT/"output/cavity-test1"
BASE = "1c4f38165e60ef479429e18bc04cd070194a1781"
INPUT = "9a7137fb510605612de53f7d2c38854b39e5022c21c91c319efda4b3fc0dff85"
GLB = "0ca930b993ba5f3791c9ce85a2792b5543ea6ad3e3763a0b1ce9eb181d4b43e8"
SOURCE_ID = "4da80164bbd94cfe8d13645d0f4b6d72"
PRODUCTION = "hdjn6g37daci4w"
VOLUME = "2eqou34alb"
API = "https://api.runpod.io/v2/serverless"
IMAGE = "ghcr.io/amrnabil12/spatiala-trellis2:sha-"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def baseline():
    receipt = read(SOURCE/"job-receipt.json")
    params = GenerationParams.model_validate(receipt["params"]).model_dump()
    fp = fingerprint(INPUT, params)
    manifest = validate_manifest(read(SOURCE/"manifest.json"), SOURCE_ID, fp)
    glb = SOURCE/"motherboard_new.glb"
    memory = read(SOURCE/"device-memory.json")
    check(receipt["client_job_id"] == SOURCE_ID and receipt["request_fingerprint"] == fp
          and receipt["endpoint_id"] == PRODUCTION and manifest["revision"] == BASE
          and receipt["input_sha256"] == sha256_file(SOURCE/"input.png") == INPUT
          and sha256_file(glb) == manifest["artifact"]["sha256"] == GLB
          and validate_glb(glb) == manifest["artifact"]["bytes"] and manifest["decoded_resolution"] == 1536
          and memory["peak_device_used_bytes"] == manifest["device_memory"]["peak_device_used_bytes"],
          "Historical artifact or receipt mismatch")
    config = Config.model_validate_json((ROOT/"runpod/motherboard.json").read_bytes())
    return config, params, manifest


def table(folder, report, reference):
    """One row per view, region and threshold. Controls flag drift without fitting."""
    columns = ["stage", "capture_s", "operator", "operator_s", "device_used_bytes", "vertices", "faces", "skip",
               "view", "region", "role", "no_hit", "second_hit", "p05", "p50", "p95", "threshold",
               "shallow", "recessed", "largest_recess_px", "largest_recess_area", "control_drift",
               "added_local", "removed_local", "boundary_edges", "loops"]
    with (folder/"stages.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        preceding = {}
        for i, row in enumerate(report["stages"], 1):
            data = {k: row[k] for k in columns if k in row}
            data["skip"] = row.get("skipped") or ", ".join(row.get("incomplete", []))
            if not row.get("views"):
                writer.writerow(data)
            for name, view in row.get("views", {}).items():
                path = folder/f"{i:02}-{row['stage']}-{name}.npz"
                changes = {}
                if path.exists():
                    with np.load(path, allow_pickle=False) as z:
                        if "triangles" in z:
                            tri = z["triangles"]
                            if row["space"] == "upstream":
                                tri = tri[:, :, [0, 2, 1]]
                                tri[:, :, 2] *= -1
                            # Compare exact positions, independent of UV indices and winding.
                            tri[tri == 0] = 0
                            points = np.ascontiguousarray(tri).view("V12").reshape(-1, 3)
                            keys = np.sort(points, axis=1).view("V36").ravel()
                            if name in preceding:
                                prev = preceding[name]
                                same = np.intersect1d(keys, prev).size
                                changes = dict(added_local=len(np.unique(keys))-same,
                                               removed_local=len(np.unique(prev))-same)
                            preceding[name] = keys
                topo = view["topology"]
                for key, stats in view["regions"].items():
                    pct = stats["relative_p05_p50_p95"]
                    control = stats["role"] in ("rim", "housing", "control")
                    base = reference[name]["regions"][key]
                    drift = control and (not pct or abs(pct[1]-base["relative_p05_p50_p95"][1]) > .002
                                         or abs(stats["no_hit"]-base["no_hit"]) > .05)
                    for entry in stats["sensitivity"]:
                        writer.writerow(dict(data, **changes, view=name, region=key, role=stats["role"],
                                             no_hit=stats["no_hit"], second_hit=stats["second_hit"],
                                             **dict(zip(("p05", "p50", "p95"), pct)), **entry,
                                             boundary_edges=topo.get("boundary_edges"), loops=topo.get("loops"),
                                             control_drift=drift))
        for missing in report["missing"]:
            writer.writerow(dict(stage=missing, skip="missing"))


def calibrate(config, params, manifest):
    library = OUT/"libgeometry_depth.so"
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
                    str(ROOT/"runpod/geometry_depth.cpp"), "-o", str(library)], check=True)
    folder = OUT/"calibration"
    if folder.exists():
        folder = OUT/("calibration-"+os.urandom(4).hex())
    trace = CavityTrace(folder, config, dict(input_sha256=INPUT, params=params, **manifest), DepthRaster(library))
    row = trace.capture("serialized_glb", trace.serialized, SOURCE/"motherboard_new.glb")
    report = trace.finish(["serialized_glb"])
    check(report["complete"], f"Calibration incomplete: {row.get('skipped', row.get('incomplete'))}")
    check((row["vertices"], row["faces"]) == (1683409, 1895595), "Reference mesh changed")
    for view in ("rear", "oblique"):
        for key in ("upper", "lower"):
            stats = row["views"][view]["regions"][key]
            check(stats["no_hit"] < .01 and stats["sensitivity"][0]["shallow"] > .99,
                  "Reference does not reproduce shallow target")
    table(folder, report, row["views"])
    save_receipt(OUT/"calibration.json", dict(folder=folder.name, report_sha256=sha256_file(folder/"report.json")))
    print("Reference verified", folder, config.digest(), manifest["request_fingerprint"])


def reference(config):
    info = read(OUT/"calibration.json")
    check(re.fullmatch("calibration(-[0-9a-f]{8})?", info["folder"]), "Invalid calibration directory")
    path = OUT/info["folder"]/"report.json"
    report = read(path)
    check(info["report_sha256"] == sha256_file(path) and report["config_sha256"] == config.digest()
          and report["complete"] and report["stages"][0]["sha256"] == GLB, "Recalibrate before deployment")
    return report["stages"][0]["views"]


def endpoint_spec(source, sha):
    check(source["id"] == PRODUCTION and source["type"] == "QUEUE" and source["gpu"]["count"] == 1,
          "Check the source endpoint configuration")
    check(VOLUME in source.get("networkVolumes", []) or
          any(m["volumeId"] == VOLUME for m in source.get("mounts", {}).get("network", [])),
          "Source endpoint volume changed")
    env = source["env"]
    quota = int(env["SPATIALA_VOLUME_QUOTA_BYTES"])
    check(quota > 3*1024**3, "Missing volume quota")
    # Copy only non-secret runtime settings. Reuse the mounted, populated HF cache.
    keep = ("HF_HOME", "TRELLIS2_MODEL_ID", "TRITON_CACHE_DIR", "FLEX_GEMM_AUTOTUNE_CACHE_PATH",
            "FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF",
            "SPARSE_CONV_BACKEND", "ATTN_BACKEND", "SPARSE_ATTN_BACKEND")
    runtime = {key: env[key] for key in keep if key in env}
    runtime.update(commit_id=sha, SPATIALA_WORKER_MODE="queue", SPATIALA_GPU_TIER="48",
                   SPATIALA_VOLUME_QUOTA_BYTES=str(quota), SPATIALA_QUALIFIED_PIPELINES="1536_cascade",
                   SPATIALA_CAVITY_TRACE="1", SPATIALA_1536_SPARSE_SDPA="1", SPATIALA_MEMORY_ONLY="1",
                   SPATIALA_RELEASE_UPSAMPLE_CACHE="0", SPATIALA_VANILLA_EXPORT="0",
                   SPATIALA_MEM_PROFILE="0", SPATIALA_GEOMETRY_DEPTH="0", SPATIALA_DUAL_GRID_ROI="0",
                   SPATIALA_GEOMETRY_TRACE="0")
    if os.getenv("SPATIALA_HF_SECRET_REF"):
        runtime["HF_TOKEN"] = os.environ["SPATIALA_HF_SECRET_REF"]
    gpu = {k: source["gpu"][k] for k in ("count", "pools", "minCudaVersion", "allowedCudaVersions")
           if source["gpu"].get(k)}
    check(gpu.get("pools"), "Missing GPU pools")
    return dict(name="cavity-"+sha[:10], type="QUEUE", image=IMAGE+sha, env=runtime,
                disk=source["disk"], registry=source.get("registry"), gpu=gpu,
                workers=dict(min=0, max=1, idleTimeout=5), dataCenterIds=["US-IL-1"],
                mounts=dict(network=[dict(volumeId=VOLUME)]), timeout=1800000)


def deploy():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    sha = git("rev-parse", "HEAD")
    check(git("branch", "--show-current") == "diagnose/cavity-preservation" and sha != BASE and
          not git("status", "--porcelain", "--untracked-files=no"), "Commit the diagnostic branch first")
    check(git("rev-parse", "origin/diagnose/cavity-preservation") == sha, "Push this exact branch first")
    headers = {"Authorization": "Bearer "+os.environ["RUNPOD_API_KEY"]}
    with httpx.Client(headers=headers, timeout=45) as session:
        source = session.get(API+"/"+PRODUCTION).raise_for_status().json()
        spec = endpoint_spec(source, sha)
        path = OUT/"deployment.json"
        # Exclusive creation also prevents a second create after an ambiguous timeout.
        with path.open("x") as f:
            json.dump(dict(revision=sha, state="pending", name=spec["name"]), f)
        response = session.post(API, json=spec).raise_for_status().json()
        check(response["id"] != PRODUCTION and response["image"] == IMAGE+sha, "Unexpected endpoint")
        save_receipt(path, dict(revision=sha, endpoint_id=response["id"], image=response["image"]))
        print("Created isolated queue", response["id"], IMAGE+sha)


def retrieve(client, receipt, manifest, revision, ref):
    check(manifest["revision"] == revision, "Wrong worker image")
    attempt = manifest["attempt_id"]
    dest = OUT/attempt
    dest.mkdir(exist_ok=True)
    volume = client.volume
    prefix = manifest["profile_prefix"]
    check(prefix, "No diagnostic profile in manifest")
    save_receipt(dest/"manifest.json", manifest)
    client.download(OUT/"job-receipt.json", dest/"mesh.glb")
    memory_key = f"queue-jobs/{receipt['client_job_id']}/attempts/{attempt}/device-memory.json"
    check(manifest["device_memory"]["key"] == memory_key, "Wrong memory report path")
    memory = volume.json(memory_key)
    check(memory["peak_device_used_bytes"] == manifest["device_memory"]["peak_device_used_bytes"],
          "Memory report mismatch")
    save_receipt(dest/"device-memory.json", memory)

    def fetch(name, limit, sha):
        check(re.fullmatch(r"[a-zA-Z0-9_-]+\.(?:jsonl?|npz|png|txt)", name), "Invalid evidence name")
        with volume.client.get_object(Bucket=volume.bucket, Key=prefix+name)["Body"] as body:
            data = body.read(limit+1)
        check(len(data) <= limit and hashlib.sha256(data).hexdigest() == sha, "Corrupt evidence "+name)
        (dest/name).write_bytes(data)

    fetch("index.json", 1024**2, manifest["cavity_index_sha256"])
    files = read(dest/"index.json")
    check(len(files) <= 512 and sum(f["bytes"] for f in files.values()) <= BUDGET, "Oversized profile")
    for name, item in files.items():
        check(0 <= item["bytes"] <= BUDGET and name not in
              ("manifest.json", "device-memory.json", "index.json"), "Invalid artifact")
        fetch(name, item["bytes"], item["sha256"])
    report = read(dest/"report.json")
    check(report["job_id"] == receipt["client_job_id"] and report["attempt_id"] == attempt
          and report["request_fingerprint"] == receipt["request_fingerprint"]
          and report["config_sha256"] == receipt["cavity_config_sha256"]
          and report["revision"] == revision and report["input_sha256"] == INPUT, "Trace identity mismatch")
    for stage in report["stages"]:
        if stage["stage"] == "serialized_glb" and "skipped" not in stage:
            check(stage["sha256"] == manifest["artifact"]["sha256"], "Different serialized GLB")
    table(dest, report, ref)
    with zipfile.ZipFile(OUT/(attempt+".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        for name in [*files, "manifest.json", "device-memory.json", "index.json", "stages.csv"]:
            archive.write(dest/name, name)
        archive.write(OUT/"job-receipt.json", "job-receipt.json")
    print("Evidence", dest, "complete", report["complete"], "decoded", manifest["decoded_resolution"],
          "within budget", memory["observed_within_budget"])


def run(action, config, params, ref):
    deployment = read(OUT/"deployment.json")
    endpoint = deployment["endpoint_id"]
    check(re.fullmatch("[a-zA-Z0-9_-]{8,64}", endpoint) and endpoint != PRODUCTION and deployment["image"] == IMAGE+deployment["revision"],
          "Expected an isolated diagnostic deployment")
    settings = Trellis2Settings(endpoint_id=endpoint, api_key=os.getenv("RUNPOD_API_KEY"),
                               pipeline_type="1536_cascade", enhance_2d=False, s3_bucket=VOLUME,
                               s3_endpoint="https://s3api-us-il-1.runpod.io", s3_region="us-il-1")
    client = RunpodQueueClient(settings, VolumeStore(settings))
    path = OUT/"job-receipt.json"
    if action == "submit":
        check(not path.exists(), "Receipt exists. Use resume, never resubmit.")
        with httpx.Client(headers={"Authorization": "Bearer "+os.environ["RUNPOD_API_KEY"]}, timeout=30) as api:
            actual = api.get(API+"/"+endpoint).raise_for_status().json()
        env = actual["env"]
        check(actual["image"] == deployment["image"] and env.get("commit_id") == deployment["revision"]
              and env.get("SPATIALA_CAVITY_TRACE") == "1" and env.get("SPATIALA_MEMORY_ONLY") == "1"
              and env.get("SPATIALA_1536_SPARSE_SDPA") == "1"
              and env.get("SPATIALA_QUALIFIED_PIPELINES") == "1536_cascade"
              and actual["workers"]["max"] == 1, "Diagnostic endpoint settings changed")
        check(client.execution_timeout_ms() == 1800000, "Restore the historical execution timeout")
        source = SOURCE/"input.png"
        with path.open("x") as lock:
            lock.write("{}")
        receipt = client.submit(source, params, path, "motherboard", source, cavity=config)
    else:
        receipt = read(path)
    check(receipt["endpoint_id"] == endpoint and receipt["cavity_config_sha256"] == config.digest()
          and receipt["request_fingerprint"] == fingerprint(INPUT, params), "Receipt mismatch")
    manifest = client.wait(receipt)
    retrieve(client, receipt, manifest, deployment["revision"], ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["calibrate", "deploy", "submit", "resume"])
    args = parser.parse_args()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    config, params, manifest = baseline()
    if args.action == "calibrate":
        calibrate(config, params, manifest)
        return
    ref = reference(config)
    if args.action == "deploy":
        deploy()
    else:
        run(args.action, config, params, ref)


if __name__ == "__main__":
    main()
