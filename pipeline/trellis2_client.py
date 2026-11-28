"""Remote TRELLIS.2 reconstruction client for the RunPod FastAPI server.

The 3D model runs on the remote worker. Optional image enhancement runs through
the Gemini API before submitting the image.
"""
from __future__ import annotations

import logging
import mimetypes
import os
import shutil
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

import httpx

from .config import OUTPUT_DIR, Trellis2Settings, safe_name

log = logging.getLogger(__name__)
_TRANSIENT_GATEWAY_CODES = {502, 504, 520, 521, 522, 523, 524}


def _read_1536_setting(name: str) -> str:
    value = os.environ.get(name)
    if value is not None:
        return value.strip()
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                value, _ = winreg.QueryValueEx(key, name)
                if isinstance(value, str):
                    return value.strip()
        except FileNotFoundError:
            pass
    return ""


@dataclass(frozen=True)
class Trellis2Result:
    """Output paths for one TRELLIS.2 reconstruction."""

    name: str
    glb_path: Path
    input_path: Path

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "glb": self.glb_path.as_posix(),
            "input": self.input_path.as_posix(),
        }


class Trellis2RemoteReconstructor:
    """Submits images to a RunPod TRELLIS.2 pod and downloads textured GLB files."""

    def __init__(
        self,
        settings: Trellis2Settings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or Trellis2Settings()
        high_resolution = self.settings.pipeline_type == "1536_cascade"
        url_variable = "TRELLIS2_1536_POD_URL" if high_resolution else "TRELLIS2_POD_URL"
        default_url = (
            _read_1536_setting(url_variable)
            if high_resolution
            else os.environ.get(url_variable, "").strip()
        ).rstrip("/")
        raw_url = self.settings.pod_url.strip() or default_url
        if not raw_url:
            raise ValueError(
                f"TRELLIS.2 pod URL is not configured. Pass --pod-url or set {url_variable}."
            )
        self.pod_url = raw_url.rstrip("/")

        if self.settings.api_key is not None:
            self.api_key: str | None = self.settings.api_key.strip() or None
        elif high_resolution:
            self.api_key = None
            if self.pod_url == default_url:
                self.api_key = _read_1536_setting("TRELLIS2_1536_API_KEY") or None
                if self.api_key is None:
                    raise ValueError("Set TRELLIS2_1536_API_KEY or pass --api-key for the 1536 endpoint.")
        else:
            self.api_key = os.environ.get("TRELLIS2_API_KEY", "").strip() or None

        self._http_client = http_client

    def _auth_headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        return {"Authorization": f"Bearer {self.api_key}"}

    @contextmanager
    def _client(self) -> Iterator[httpx.Client]:
        if self._http_client is not None:
            yield self._http_client
            return
        timeout = httpx.Timeout(connect=15.0, read=60.0, write=60.0, pool=15.0)
        limits = httpx.Limits(max_keepalive_connections=0)
        with httpx.Client(timeout=timeout, limits=limits) as client:
            yield client

    @staticmethod
    def _raise_for_status(response: httpx.Response, action: str) -> None:
        if response.status_code < 400:
            return
        detail = response.text.strip()
        try:
            payload = response.json()
            if isinstance(payload, dict) and "detail" in payload:
                detail = str(payload["detail"])
        except Exception:
            pass
        if detail.lstrip().lower().startswith(("<!doctype", "<html")):
            detail = f"{response.reason_phrase or 'Gateway error'} (RunPod/Cloudflare HTML error page)"
        raise RuntimeError(f"TRELLIS.2 pod {action} failed ({response.status_code}): {detail}")

    def health(self) -> dict:
        """Query the RunPod server /health endpoint."""
        with self._client() as client:
            resp = client.get(f"{self.pod_url}/health", headers=self._auth_headers(), timeout=15.0)
            self._raise_for_status(resp, "health check")
            return resp.json()

    def reconstruct(self, image_path: str | Path, out_dir: Path) -> Trellis2Result:
        """Upload one image, poll until completion, and save mesh.glb in out_dir."""
        src_path = Path(image_path).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(src_path)

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        input_copy = out_dir / f"input{src_path.suffix.lower() or '.png'}"
        if src_path != input_copy.resolve():
            shutil.copy2(src_path, input_copy)

        s = self.settings
        upload_path = src_path
        if s.enhance_2d:
            from .image_prep import enhance_image_for_3d

            upload_path = enhance_image_for_3d(
                src_path, out_dir / "input_enhanced.png",
                api_key=s.gemini_api_key, model=s.gemini_model,
            )
            input_copy = upload_path
        mime_type = mimetypes.guess_type(upload_path.name)[0] or "application/octet-stream"
        form_data = {
            "pipeline_type": s.pipeline_type,
            "seed": str(s.seed),
            "decimation_target": str(s.decimation_target),
            "texture_size": str(s.texture_size),
            "remesh": "true" if s.remesh else "false",
            "remesh_band": str(s.remesh_band),
            "remesh_project": str(s.remesh_project),
            "preprocess_image": "true" if s.preprocess_image else "false",
            "extension_webp": "true" if s.extension_webp else "false",
        }
        headers = self._auth_headers()
        submission_headers = {**headers, "Idempotency-Key": uuid.uuid4().hex}

        with self._client() as client:
            phase_timeout = max(1.0, s.timeout_seconds)
            submit_deadline = time.monotonic() + phase_timeout
            submit_resp: httpx.Response | None = None
            log.info("[%s] submitting job to %s", src_path.name, self.pod_url)
            while True:
                try:
                    with upload_path.open("rb") as fh:
                        submit_resp = client.post(
                            f"{self.pod_url}/jobs",
                            headers=submission_headers,
                            files={"image": (upload_path.name, fh, mime_type)},
                            data=form_data,
                        )
                    if submit_resp.status_code in _TRANSIENT_GATEWAY_CODES:
                        reason = f" {submit_resp.reason_phrase}" if submit_resp.reason_phrase else ""
                        wait_reason = f"HTTP {submit_resp.status_code}{reason}"
                    elif submit_resp.status_code == 400 and "failed to assign worker" in submit_resp.text.lower():
                        wait_reason = "RunPod: failed to assign worker"
                    elif submit_resp.status_code == 503 and "failed to initialize" not in submit_resp.text.lower():
                        wait_reason = submit_resp.text.strip() or "503 Service Unavailable"
                    else:
                        break
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    wait_reason = str(exc) or type(exc).__name__

                remaining = submit_deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out submitting TRELLIS.2 job for {src_path.name} after {s.timeout_seconds}s"
                    )
                log.info(
                    "[%s] worker is starting or loading weights from cache (%s); waiting...",
                    src_path.name,
                    wait_reason,
                )
                time.sleep(min(max(s.poll_interval, 1.0), remaining))

            self._raise_for_status(submit_resp, "job submission")
            job_info = submit_resp.json()
            job_id = job_info["job_id"]
            init_status = job_info.get("status")
            init_stage = job_info.get("stage")
            if init_status == "loading_weights":
                log.info(
                    "[%s] queued job %s (model is loading weights: %s)",
                    src_path.name,
                    job_id,
                    init_stage or "loading",
                )
            else:
                log.info("[%s] queued job %s", src_path.name, job_id)

            # Give weight loading and each active inference stage independent stall budgets so a
            # cold image pull or multi-stage 1536_cascade + 2M-face + 4K bake never times out mid-progress.
            deadline = time.monotonic() + phase_timeout
            overall_deadline = time.monotonic() + max(phase_timeout * 4.0, 2400.0)
            inference_started = init_status == "running"
            last_state: tuple[str | None, str | None] = (init_status, init_stage)
            while True:
                try:
                    poll_resp = client.get(
                        f"{self.pod_url}/jobs/{job_id}", headers=headers, timeout=30.0
                    )
                    if poll_resp.status_code in _TRANSIENT_GATEWAY_CODES:
                        log.warning(
                            "[%s] transient poll gateway error for %s (HTTP %d); retrying",
                            src_path.name,
                            job_id,
                            poll_resp.status_code,
                        )
                    elif poll_resp.status_code == 400 and "failed to assign worker" in poll_resp.text.lower():
                        log.warning(
                            "[%s] transient poll error for %s (RunPod: failed to assign worker); retrying",
                            src_path.name,
                            job_id,
                        )
                    else:
                        self._raise_for_status(poll_resp, f"status poll ({job_id})")
                        status_data = poll_resp.json()
                        job_status = status_data.get("status")
                        job_stage = status_data.get("stage")
                        if job_status == "running" and not inference_started:
                            inference_started = True
                            deadline = min(overall_deadline, time.monotonic() + phase_timeout)
                        state = (job_status, job_stage)
                        if state != last_state:
                            if job_stage and job_stage != job_status:
                                log.info("[%s] job %s -> %s (%s)", src_path.name, job_id, job_status, job_stage)
                            else:
                                log.info("[%s] job %s -> %s", src_path.name, job_id, job_status)
                            last_state = state
                            deadline = min(overall_deadline, time.monotonic() + phase_timeout)

                        if job_status == "completed":
                            break
                        if job_status == "failed":
                            raise RuntimeError(
                                f"TRELLIS.2 job {job_id} failed: {status_data.get('error') or 'unknown error'}"
                            )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    log.warning("[%s] transient poll error for %s (%s); retrying", src_path.name, job_id, exc)

                remaining = min(deadline, overall_deadline) - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for TRELLIS.2 job {job_id} after {s.timeout_seconds}s"
                    )
                if s.poll_interval > 0:
                    time.sleep(min(s.poll_interval, remaining))

            glb_path = out_dir / "mesh.glb"
            log.info("[%s] downloading %s -> %s", src_path.name, job_id, glb_path)
            dl_timeout = httpx.Timeout(connect=30.0, read=max(300.0, phase_timeout), write=60.0, pool=30.0)
            def download(resource: str, destination: Path) -> None:
                partial = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.part")
                try:
                    with client.stream(
                        "GET", f"{self.pod_url}/jobs/{job_id}/{resource}", headers=headers, timeout=dl_timeout
                    ) as response:
                        self._raise_for_status(response, f"{resource} download ({job_id})")
                        with partial.open("wb") as out_fh:
                            for chunk in response.iter_bytes():
                                out_fh.write(chunk)
                    partial.replace(destination)
                finally:
                    partial.unlink(missing_ok=True)

            download("glb", glb_path)

        return Trellis2Result(name=safe_name(src_path.stem), glb_path=glb_path, input_path=input_copy)

    def reconstruct_many(
        self, image_paths: Iterable[str | Path], output_root: Path = OUTPUT_DIR
    ) -> list[Trellis2Result]:
        """Reconstruct multiple images into a timestamped output folder."""
        run_dir = Path(output_root) / datetime.now().strftime("%Y%m%d_%H%M%S")
        results = []
        for idx, path in enumerate(image_paths):
            sub = run_dir / f"{idx:02d}_{safe_name(Path(path).stem)}"
            results.append(self.reconstruct(path, sub))
        log.info("Saved %d TRELLIS.2 model(s) to %s", len(results), run_dir)
        return results
