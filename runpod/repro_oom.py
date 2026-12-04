"""Replay exact uploaded bytes on a dedicated Spatiala GPU worker. See --help."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import traceback


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect_glb(path):
    data = path.read_bytes()
    magic, version, size, n, kind = struct.unpack_from("<4sIIII", data)
    if (magic, version, size, kind) != (b"glTF", 2, len(data), 0x4E4F534A):
        raise ValueError("Invalid GLB header")
    scene = json.loads(data[20:20+n])
    primitives = [p for mesh in scene.get("meshes", []) for p in mesh["primitives"]]
    if not primitives or not scene.get("textures"):
        raise ValueError("GLB missing mesh primitives or textures")
    acc = scene["accessors"]
    return dict(glb_sha256=digest(data), glb_bytes=len(data), primitives=len(primitives),
                vertices=sum(acc[p["attributes"]["POSITION"]]["count"] for p in primitives),
                indices=sum(acc[p["indices"]]["count"] for p in primitives if "indices" in p),
                textures=len(scene["textures"]), materials=len(scene.get("materials", [])))


def read_trace(job_dir):
    files = list(job_dir.glob("profile-*/events.jsonl"))
    if not files:
        return {}
    events = [json.loads(line) for line in files[0].read_text().splitlines()]
    data, active, stages = {}, [], []
    for e in events:
        if e["event"] == "enter":
            active.append(e)
        if e["event"] == "exit" and active:
            entry = active.pop()
            if entry["stage"] == e["stage"]:
                stages.append(dict(stage=e["stage"], step=e["step"], failed=e["failed"],
                                   entry_bytes=entry["mem"]["allocated"], exit_bytes=e["mem"]["allocated"],
                                   peak_bytes=e["mem"]["peak"], peak_reserved_bytes=e["mem"]["peak_reserved"],
                                   free_on_exit=e["mem"]["free"], seconds=e["elapsed"]))
                if e["stage"] == "2.condition" and e.get("output"):
                    resolution = entry["data"][0][1]
                    data[f"cond_{resolution}_tokens"] = e["output"]["cond_tokens"]
        if e["event"] == "enter" and e["stage"] == "sample.shape_slat_flow_model_1024":
            data["hr_tokens"] = e["data"]["noise"]["tokens"]
            data["hr_entry_alloc_bytes"] = e["mem"]["allocated"]
        if e["event"] == "exit" and e["stage"] == "sample.shape_slat_flow_model_1024":
            data["hr_peak_bytes"] = e["mem"]["peak"]
            data["hr_peak_increment_bytes"] = e["mem"]["peak"] - data["hr_entry_alloc_bytes"]
        if e["event"] == "exit" and e["stage"] == "trellis2.models.sc_vaes.fdg_vae.flexible_dual_grid_to_mesh":
            data["mesh_peak_alloc_bytes"] = e["mem"]["peak"]
        if e["event"] == "enter" and e["stage"] == "6.shape.high":
            data["sampled_resolution"] = e["data"].get("hr_resolution")
        if e["event"] == "oom":
            data.update(failure_stage=e["stage"], failure_step=e["step"])
        if e["event"] == "exit" and e["stage"] == "job":
            data["peak_alloc_bytes"] = e["mem"]["peak"]
            data["peak_reserved_bytes"] = e["mem"]["peak_reserved"]
    free = [e["mem"]["free"] for e in events if "free" in e.get("mem", {})]
    if free:
        data["min_sampled_free_bytes"] = min(free)
    if stages:
        with (job_dir / "stages.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=stages[0])
            writer.writeheader()
            writer.writerows(stages)
    return data


def run_cell(args):
    # Use the repo's vendor tree in a checkout and the image PYTHONPATH in /app.
    root = Path(__file__).resolve().parent.parent
    if (root / "trellis2").is_dir():
        sys.path.insert(0, str(root))
    if args.stock_server:
        spec = importlib.util.spec_from_file_location("stock_spatiala_server", args.stock_server)
        server = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = server
        spec.loader.exec_module(server)
    else:
        import server
    import torch

    engine = server.Trellis2Engine()
    if not torch.cuda.is_available():
        raise RuntimeError(f"No CUDA device (torch={torch.__version__}, CUDA build={torch.version.cuda})")
    engine._load_worker()
    if engine.status != "ready":
        raise RuntimeError(f"Weight load failed: {engine.error}")
    from trellis2.models.sc_vaes.fdg_vae import flexible_dual_grid_to_mesh
    mesh_sha256 = digest(Path(flexible_dual_grid_to_mesh.__code__.co_filename).read_bytes())
    engine.validate_pipeline_gpu(args.pipeline)
    params = server.GenerationParams(pipeline_type=args.pipeline, seed=args.seed, texture_size=args.texture,
                                     decimation_target=args.decimation_target)
    payload = args.image.read_bytes()
    for index in range(1, args.repeat + 1):
        folder = args.out / str(index)
        folder.mkdir()
        os.environ["SPATIALA_MEM_DIR"] = str(folder)
        image = server._decode_uploaded_image(payload)
        row = dict(index=index, input_sha256=digest(payload), image_size=str(image.size),
                   seed=args.seed, pipeline=args.pipeline, texture=args.texture,
                   worker_sha256=digest(Path(server.__file__).read_bytes()), mesh_converter_sha256=mesh_sha256,
                   gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, cuda_version=torch.version.cuda,
                   pid=os.getpid(), quality="no GLB", status="failed")
        cuda = torch.cuda
        cuda.synchronize()
        row.update(pre_alloc_bytes=cuda.memory_allocated(), pre_reserved_bytes=cuda.memory_reserved(),
                   pre_free_bytes=cuda.mem_get_info()[0], total_bytes=cuda.mem_get_info()[1])
        cuda.reset_peak_memory_stats()
        start = time.monotonic()
        try:
            # Same lock, validation, pipeline, OOM cleanup and exporter as /jobs.
            with torch.inference_mode() if args.inference_mode else nullcontext():
                engine.generate_glb(image, params, folder / "mesh.glb")
            row.update(status="ok")
        except Exception as error:
            row["error"] = str(error)
            traceback.print_exc()
        row["seconds"] = round(time.monotonic() - start, 3)
        cuda.synchronize()
        row.update(post_alloc_bytes=cuda.memory_allocated(), post_reserved_bytes=cuda.memory_reserved(),
                   post_free_bytes=cuda.mem_get_info()[0], peak_alloc_bytes=cuda.max_memory_allocated(),
                   peak_reserved_bytes=cuda.max_memory_reserved())
        row.update(read_trace(folder))
        row["delta_alloc_bytes"] = row["post_alloc_bytes"] - row["pre_alloc_bytes"]
        row["delta_reserved_bytes"] = row["post_reserved_bytes"] - row["pre_reserved_bytes"]
        if row["status"] == "ok":
            try:
                row.update(inspect_glb(folder / "mesh.glb"))
                row["quality"] = "mesh and textures present; visual review pending"
            except Exception as error:
                row.update(status="invalid_glb", error=str(error))
        (folder / "result.json").write_text(json.dumps(row, indent=2))


def plan(args):
    main = (args.pipeline, args.texture)
    cases = [main]
    if args.matrix:
        cases = [("1024_cascade", 2048), ("1024_cascade", 1024), ("1024", 1024),
                 ("1024", 2048), ("512", 2048), ("512", 1024)]
    if not args.candidate_only:
        for pipeline, texture in cases:
            yield "baseline", "original", args.image, pipeline, texture
    if args.candidate_env or args.inference_mode:
        for pipeline, texture in reversed(cases):
            yield "candidate", "original", args.image, pipeline, texture
    if args.matrix:
        from PIL import Image
        small = args.out / "input-small.png"
        with Image.open(args.image) as im:
            im.resize(tuple(max(1, n // 2) for n in im.size), Image.Resampling.LANCZOS).save(small)
        for variant, path in [("smaller", small), ("cleaner", args.clean_image)]:
            yield "baseline", variant, path, "1024_cascade", 2048


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path, help="exact original upload, or a saved input_enhanced.png")
    ap.add_argument("--out", required=True, type=Path, help="new output directory")
    ap.add_argument("--pipeline", choices=["512", "1024", "1024_cascade", "1536_cascade"], default="1024_cascade")
    ap.add_argument("--texture", type=int, choices=[1024, 2048], default=2048)
    ap.add_argument("--decimation-target", type=int, default=300000, help="export target for this replay")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeat", type=int, default=1, help="consecutive jobs on one loaded engine per cell")
    ap.add_argument("--verify", action="store_true",
                    help="three jobs in one process; fail on retained allocated/reserved bytes or lost driver free bytes")
    ap.add_argument("--matrix", action="store_true", help="six settings per arm, plus input controls")
    ap.add_argument("--clean-image", type=Path, help="same subject, dimensions and mode, cleaner background")
    cand = ap.add_mutually_exclusive_group()
    cand.add_argument("--candidate-env", help="single ATTN_BACKEND, SPARSE_ATTN_BACKEND or PYTORCH_CUDA_ALLOC_CONF assignment")
    cand.add_argument("--inference-mode", action="store_true", help="one candidate: wrap the same call in torch.inference_mode")
    ap.add_argument("--candidate-only", action="store_true", help="run selected treatment alone (e.g. three warm jobs)")
    ap.add_argument("--unprofiled", action="store_true", help="no hooks, history or stage resets, retain job-level CUDA counters")
    ap.add_argument("--stock-server", type=Path, help="pristine server.py for an unprofiled stock baseline")
    ap.add_argument("--reference-glb", type=Path, help="matching successful reference for this single setting")
    ap.add_argument("--cell", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.repeat < 1 or not args.image.is_file():
        ap.error("supply a readable image and --repeat >= 1")
    if args.verify:
        if args.matrix or args.repeat not in (1, 3):
            ap.error("--verify uses one setting and three jobs per arm")
        args.repeat = 3
    if args.stock_server and not args.stock_server.is_file():
        ap.error("--stock-server must point to an existing pristine server.py")
    if args.cell:
        run_cell(args)
        return 0
    if args.stock_server:
        if args.matrix or args.inference_mode or args.candidate_env:
            ap.error("--stock-server is a single-setting baseline")
        args.unprofiled = True
    if args.matrix and (not args.clean_image or not args.clean_image.is_file()):
        ap.error("--matrix needs --clean-image (supplied input-clean.png for the attached bust)")
    if args.matrix:
        from PIL import Image
        with Image.open(args.image) as a, Image.open(args.clean_image) as b:
            if (a.mode, a.size) != (b.mode, b.size):
                ap.error("the clean control must match original dimensions and color mode")
    if args.reference_glb and (args.matrix or not args.reference_glb.is_file()):
        ap.error("--reference-glb is for a single setting and requires a readable GLB")
    if args.candidate_only and (args.matrix or not (args.candidate_env or args.inference_mode)):
        ap.error("--candidate-only needs a candidate and a single setting")
    if args.candidate_env:
        key, sep, value = args.candidate_env.partition("=")
        if not sep or not value or key not in {"ATTN_BACKEND", "SPARSE_ATTN_BACKEND", "PYTORCH_CUDA_ALLOC_CONF"}:
            ap.error("invalid candidate environment assignment")
        if os.getenv(key) == value:
            ap.error("candidate is already set to that value")
    if args.out.exists():
        ap.error("choose a new --out directory to keep prior evidence")
    args.out.mkdir(parents=True)
    rows, references = [], {}
    for arm, variant, image, pipeline, texture in plan(args):
        folder = args.out / f"{arm}-{variant}-{pipeline}-{texture}"
        folder.mkdir()
        cmd = [sys.executable, str(Path(__file__).resolve()), str(image.resolve()), "--cell",
               "--out", str(folder.resolve()), "--pipeline", pipeline, "--texture", str(texture),
               "--decimation-target", str(args.decimation_target), "--seed", str(args.seed), "--repeat", str(args.repeat)]
        if args.stock_server:
            cmd += ["--stock-server", str(args.stock_server.resolve())]
            arm = "stock"
        env = dict(os.environ, SPATIALA_MEM_PROFILE="0" if args.unprofiled else "1")
        treatment = "none"
        if arm == "candidate":
            if args.inference_mode:
                cmd.append("--inference-mode")
                treatment = "torch.inference_mode"
            else:
                env[key] = value
                treatment = args.candidate_env
        print(f"{folder.name} → {folder}/worker.log", flush=True)
        with (folder / "worker.log").open("w") as output:
            process = subprocess.run(cmd, env=env, stdout=output, stderr=subprocess.STDOUT)
        cold = None
        for index in range(1, args.repeat + 1):
            path = folder / str(index) / "result.json"
            info = json.loads(path.read_text()) if path.is_file() else dict(
                status="worker_error", error=f"No result; worker exit {process.returncode}, see worker.log",
                index=index, pipeline=pipeline, texture=texture, seed=args.seed, input_sha256=digest(image.read_bytes()))
            row = dict(arm=arm, treatment=treatment, variant=variant, decimation_target=args.decimation_target, **info)
            if args.verify and "pre_free_bytes" in row:
                if cold is None:
                    cold = row
                row["returned_to_cold_baseline"] = (
                    row["post_alloc_bytes"] <= cold["pre_alloc_bytes"]
                    and row["post_reserved_bytes"] <= cold["pre_reserved_bytes"]
                    and row["post_free_bytes"] >= cold["pre_free_bytes"])
            if info.get("glb_sha256"):
                pair = (variant, pipeline, texture, info["input_sha256"])
                reference = (digest(args.reference_glb.read_bytes()) if args.reference_glb else references.get(pair))
                if reference == info["glb_sha256"]:
                    row["quality"] = "byte-identical to reference"
                if arm == "baseline" and index == 1:
                    references[pair] = info["glb_sha256"]
            rows.append(row)
        # Preserve a usable table even if a later cell crashes or is interrupted.
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with (args.out / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        if all(r["status"] == "worker_error" for r in rows[-args.repeat:]):
            print((folder / "worker.log").read_text()[-2000:], file=sys.stderr)
            return 2
    print(args.out / "results.csv")
    return int(any(r["status"] != "ok" or r.get("returned_to_cold_baseline") is False for r in rows))


if __name__ == "__main__":
    sys.exit(main())
