"""Device-wide sampled budget evidence; allocator cap is not a native-allocation guarantee."""
import json
from contextvars import ContextVar
import os
from pathlib import Path
import threading
import time

BUDGET = 45_000_000_000
MARGIN = 1024**3
_ACTIVE = ContextVar("spatiala_device_memory", default=None)

def mark_profile_stage(stage):
    """The inference-thread profiler supplies fine-grained decoder stage names."""
    monitor = _ACTIVE.get()
    if monitor is not None:
        monitor.mark(stage)


def check_active_budget():
    monitor = _ACTIVE.get()
    if monitor is None:
        return
    monitor.sample()
    with monitor.lock:
        if monitor.error or max(monitor.peaks.values(),default=0)>monitor.budget:
            raise RuntimeError("Observed device memory budget exceeded during native geometry operation")


def require_workspace(estimated_bytes, stage):
    """Preflight native estimates against remaining observed device budget.

    Release unused torch reservations first. Native sizes are estimates only.
    Never increase allocator limit or silently reduce geometry.
    """
    monitor = _ACTIVE.get()
    if monitor is None:
        return
    monitor.cuda.empty_cache()
    check_active_budget()
    free,total=monitor.cuda.mem_get_info(0)
    available=min(free,monitor.budget-(total-free))
    if estimated_bytes>available:
        raise RuntimeError(f"{stage}: estimated workspace {estimated_bytes} exceeds remaining budget {available}")


class DeviceMemory:
    def __init__(self, path, cuda, interval=0.05, budget_bytes=BUDGET):
        self.path = Path(path)
        self.cuda = cuda
        self.interval = interval
        self.budget = budget_bytes
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.stage = "initializing"
        self.peaks = {}
        self.samples = 0
        self.error = None
        self.thread = None
        self.token = None
        self.report = None

    def sample(self):
        with self.lock:
            free, total = self.cuda.mem_get_info(0)
            used = total - free
            self.samples += 1
            self.peaks[self.stage] = max(used, self.peaks.get(self.stage, 0))

    def mark(self, stage):
        self.sample()
        with self.lock:
            self.stage = stage
        self.sample()

    def loop(self):
        while not self.stop.wait(self.interval):
            try:
                self.sample()
            except Exception as exc:
                self.error = str(exc)
                return

    def __enter__(self):
        self.sample()
        _, total = self.cuda.mem_get_info(0)
        # Limit the PyTorch allocator; leave a native CUDA workspace margin.
        self.cuda.set_per_process_memory_fraction(min(1.0, (self.budget - MARGIN) / total), 0)
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        self.token = _ACTIVE.set(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.token is not None:
            _ACTIVE.reset(self.token)
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        try:
            self.sample()
        except Exception as error:
            self.error = str(error)
        peak = max(self.peaks.values(), default=0)
        report = {"budget_bytes": self.budget, "allocator_margin_bytes": MARGIN,
                  "sample_interval_seconds": self.interval, "sample_count": self.samples,
                  "peak_device_used_bytes": peak, "stage_peaks_bytes": self.peaks,
                  "peak_stage": max(self.peaks, key=self.peaks.get) if self.peaks else None,
                  "measurement_error": self.error, "generation_failed": exc_type is not None,
                  "observed_within_budget": self.samples > 0 and not self.error and peak <= self.budget,
                  "limitations": "Device-wide samples can miss short native allocation peaks; allocator cap only covers PyTorch."}
        self.report = report
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("w") as stream:
            json.dump(report, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)
        if exc_type is None and not report["observed_within_budget"]:
            raise RuntimeError("Device memory budget exceeded or sampling failed; no completion manifest published")
        return False
