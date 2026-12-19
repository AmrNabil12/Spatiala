"""Generate models with TRELLIS.2 on RunPod and open them in Unity.

    python generate.py --backend trellis2 examples/chair.png
    python generate.py examples/chair.png examples/teapot.png
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pipeline.config import (
    DEFAULT_UNITY_PROJECT,
    OUTPUT_DIR,
    UNITY_EXPORT_DIR,
    Trellis2Settings,
)
from pipeline.unity import open_in_unity


def parse_args() -> argparse.Namespace:
    t = Trellis2Settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*", type=Path, help="one or more input images")
    p.add_argument('--resume-job', type=Path, help='resume a saved job-receipt.json without resubmitting')
    p.add_argument("--backend", choices=["trellis2"], default="trellis2")
    p.add_argument("--transport", choices=["runpod_queue_s3", "runpod_queue_stream", "runpod_queue_drive"],
                   help="opt-in experimental stream delivery; requires explicit endpoint ID")
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    # TRELLIS.2 RunPod options
    p.add_argument('--endpoint-id', default=t.endpoint_id, help='override the pipeline-selected RunPod queue endpoint ID')
    p.add_argument("--api-key", default=t.api_key, help="override queue API key (otherwise route-specific key or RUNPOD_API_KEY)")
    p.add_argument(
        "--pipeline-type",
        choices=["512", "1024", "1024_cascade", "1536_cascade"],
        default=t.pipeline_type,
    )
    p.add_argument("--seed", type=int, default=t.seed)
    p.add_argument("--decimation-target", type=int, default=t.decimation_target)
    p.add_argument("--trellis-texture-size", type=int, default=t.texture_size)
    p.add_argument("--no-remesh", action="store_true", help="disable TRELLIS.2 remeshing during GLB export")
    p.add_argument("--no-enhance-2d", action="store_true", help="submit the original image directly")
    p.add_argument("--gemini-model", default=t.gemini_model, help="image enhancement model (or GEMINI_IMAGE_MODEL)")
    p.add_argument("--timeout", type=float, default=t.timeout_seconds, help="remote job timeout in seconds")
    # Unity & hand-gesture options
    p.add_argument("--unity-path", default=None, help="override path to Unity.exe")
    p.add_argument("--unity-project", type=Path, default=DEFAULT_UNITY_PROJECT, help="Unity viewer project path")
    p.add_argument("--no-unity", action="store_true", help="generate only, don't open Unity or gesture watcher")
    p.add_argument("--no-gestures", action="store_true", help="open Unity without starting hand_gesture_bridge.py")
    p.add_argument("--no-preview", action="store_true", help="run hand_gesture_bridge.py without webcam preview window")
    args = p.parse_args()
    if bool(args.images) == bool(args.resume_job):
        p.error('Provide input images OR --resume-job, not both')
    return args


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    args = parse_args()
    if args.transport:
        import os
        os.environ["SPATIALA_TRANSPORT"] = args.transport

    missing = [str(p) for p in args.images if not p.is_file()]
    if missing:
        logging.error("Image(s) not found: %s", ", ".join(missing))
        return 1

    from pipeline.trellis2_client import Trellis2RemoteReconstructor

    settings = Trellis2Settings(
        endpoint_id=args.endpoint_id,
        api_key=args.api_key,
        pipeline_type=args.pipeline_type,
        seed=args.seed,
        decimation_target=args.decimation_target,
        texture_size=args.trellis_texture_size,
        remesh=not args.no_remesh,
        enhance_2d=not args.no_enhance_2d,
        gemini_model=args.gemini_model,
        timeout_seconds=args.timeout,
    )
    reconstructor = Trellis2RemoteReconstructor(settings)
    results = ([reconstructor.resume(args.resume_job)] if args.resume_job else
               reconstructor.reconstruct_many(args.images, args.output_dir))

    for r in results:
        logging.info("  %-20s %s", r.name, r.glb_path)

    if not args.no_unity:
        try:
            launch = open_in_unity(
                results,
                unity_path=args.unity_path,
                project_path=args.unity_project,
                export_dir=UNITY_EXPORT_DIR,
                launch_gestures=not args.no_gestures,
                wait_for_load=not args.no_gestures,
                no_preview=args.no_preview,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logging.error("Model downloaded, but viewer startup failed: %s", exc)
            return 1
        for staged_path in launch["staged"]:
            logging.info("Staged for Unity: %s", staged_path)
        if launch["unity_proc"] is not None:
            logging.info("Unity started (PID %d)", launch["unity_proc"].pid)
        else:
            logging.info("Unity already open; hot-loading staged GLB.")
        if launch["gesture_proc"] is not None:
            logging.info("Hand-gesture watcher started (PID %d)", launch["gesture_proc"].pid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
