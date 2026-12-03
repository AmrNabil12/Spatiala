"""CPU regressions for wrapped OOM cleanup and nested CUDA peak accounting."""
import contextlib
import gc
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref
import threading
import types

import torch

from runpod.memory_probe import MemoryProbe
from runpod.server import _clear_oom_traceback_frames, _is_oom_like, Trellis2Engine


class MemoryDiagnosticsTests(unittest.TestCase):
    def test_exception_cycles_do_not_loop_during_cleanup(self):
        outer, inner = RuntimeError("wrapper"), MemoryError("allocation failed")
        outer.__cause__, inner.__context__ = inner, outer
        self.assertTrue(_is_oom_like(outer))
        _clear_oom_traceback_frames(outer)

    def test_mesh_assembly_dispatch_is_scoped_and_restored(self):
        probe = object.__new__(MemoryProbe)
        probe.owner, probe.stack, probe.seen_ops, probe.step = threading.get_ident(), [], set(), None
        stages = []
        probe.event = lambda *args, **kwargs: None
        @contextlib.contextmanager
        def stage(name, **kwargs):
            stages.append(name)
            yield
        probe.stage = stage
        module = types.ModuleType("trellis2.models.sc_vaes.fdg_vae")
        original = module.flexible_dual_grid_to_mesh = lambda value: value + 1
        with contextlib.ExitStack() as cleanup:
            probe.dispatch(cleanup, module, ["flexible_dual_grid_to_mesh"])
            self.assertEqual(module.flexible_dual_grid_to_mesh(4), 5)
        self.assertEqual(stages, ["trellis2.models.sc_vaes.fdg_vae.flexible_dual_grid_to_mesh"])
        self.assertIs(module.flexible_dual_grid_to_mesh, original)

    def test_chained_error_drops_inner_tensor_while_exception_is_retained(self):
        refs = []
        def extension():
            tensor = torch.ones(8)
            refs.append(weakref.ref(tensor))
            raise RuntimeError("cudaErrorMemoryAllocation")
        def inference():
            try:
                extension()
            except RuntimeError as error:
                raise RuntimeError("extension failed") from error
        try:
            inference()
        except RuntimeError as error:
            self.assertTrue(_is_oom_like(error))
            self.assertIsNotNone(refs[0]())
            _clear_oom_traceback_frames(error)
            gc.collect()
            self.assertIsNone(refs[0]())

    def test_offload_continues_if_one_module_cannot_move(self):
        engine = Trellis2Engine()
        engine.low_vram = True
        decoder = Mock(low_vram=True)
        helper = Mock()
        engine._pipeline = SimpleNamespace(models={"first": Mock(cpu=Mock(side_effect=RuntimeError())),
                                                    "shape_slat_decoder": decoder}, rembg_model=helper)
        with self.assertLogs("trellis2.server", level="ERROR"):
            self.assertFalse(engine._release_vram(offload_models=True))
        helper.cpu.assert_called_once()
        decoder.cpu.assert_called_once()
        self.assertFalse(decoder.low_vram)
        engine.status = "ready"
        engine._pipeline.run = Mock(side_effect=RuntimeError("CUDA out of memory"))
        from runpod.server import GenerationParams
        with tempfile.TemporaryDirectory() as folder, self.assertLogs("trellis2.server", level="ERROR"):
            target = Path(folder) / "mesh.glb"
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                engine.generate_glb(None, GenerationParams(), target)
            self.assertEqual(engine.health_info()["stage"], "recovery_failed")
            with self.assertRaisesRegex(RuntimeError, "Restart this worker"):
                engine.generate_glb(None, GenerationParams(), target)
            engine._pipeline.run.assert_called_once()

    def test_failed_forward_reports_step_preserves_parent_peak_and_unhooks(self):
        class Block(torch.nn.Module):
            def forward(self, x):
                raise RuntimeError("CUDA out of memory")
        mod = Block()
        cuda = Mock()
        cuda.mem_get_info.return_value = (50, 100)
        cuda.memory_stats.return_value = {}
        cuda.memory_allocated.return_value = cuda.memory_reserved.return_value = 5
        # 61 was reached before the failing child reset the device-wide peak.
        peaks = iter([5, 61, 7, 11, 11, 11, 11])
        cuda.max_memory_allocated.side_effect = lambda: next(peaks, 11)
        cuda.max_memory_reserved.return_value = 70
        cuda.memory_summary.return_value = "fixture summary"
        cuda.memory._dump_snapshot.side_effect = lambda path: Path(path).write_bytes(b"fixture")
        t = SimpleNamespace(cuda=cuda, Tensor=torch.Tensor, is_grad_enabled=torch.is_grad_enabled,
                            is_inference_mode_enabled=torch.is_inference_mode_enabled)
        engine = SimpleNamespace(_torch=t, _pipeline=SimpleNamespace(models={"block": mod}))
        with tempfile.TemporaryDirectory() as folder, patch("runpod.memory_probe._smi", return_value="fixture"):
            directory = Path(folder)
            probe = MemoryProbe(engine, directory, _is_oom_like)
            probe.stream = io.StringIO()
            with contextlib.ExitStack() as hooks:
                probe.hook(hooks, mod, "block.2")
                with self.assertRaisesRegex(RuntimeError, "out of memory"), probe.stage("6.shape.high"):
                    probe.step = 3
                    with probe.stage("step.3"):
                        mod(torch.zeros(1))
            events = [json.loads(line) for line in probe.stream.getvalue().splitlines()]
            oom, = [e for e in events if e["event"] == "oom"]
            self.assertEqual((oom["step"], oom["stage"]), (3, "6.shape.high / step.3 / block.2"))
            self.assertEqual(events[-1]["mem"]["peak"], 61)
            for file in ("snapshot.pickle", "memory-summary.txt", "traceback.txt", "live-tensors.jsonl"):
                self.assertTrue((directory / file).exists())
            self.assertFalse(mod._forward_hooks)
            self.assertFalse(mod._forward_pre_hooks)
            self.assertFalse(probe.stack)

    def test_sync_and_queued_failure_expose_stage_hint(self):
        from fastapi.testclient import TestClient
        from runpod.server import create_app
        from PIL import Image
        import time
        engine = Trellis2Engine()
        engine.status = "ready"

        def decode_tex_slat(*args, **kwargs):
            raise RuntimeError("CUDA out of memory")

        decode = types.FunctionType(decode_tex_slat.__code__, {"__name__": "trellis2.pipelines.trellis2_image_to_3d"})
        engine._pipeline = SimpleNamespace(run=decode)
        raw = io.BytesIO()
        Image.new("RGB", (2, 2)).save(raw, "PNG")
        with tempfile.TemporaryDirectory() as folder, TestClient(create_app(
                engine, Path(folder), api_key="", autoload=False)) as client:
            files = {"image": ("input.png", raw.getvalue(), "image/png")}
            response = client.post("/generate", files=files)
            self.assertEqual(response.status_code, 503)
            self.assertIn("8.texture_decode", response.json()["detail"])
            job = client.post("/jobs", files=files).json()["job_id"]
            for _ in range(200):
                status = client.get("/jobs/" + job).json()
                if status["status"] == "failed":
                    break
                time.sleep(.01)
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["error"], response.json()["detail"])
            self.assertNotIn("diffusion_inference", status["error"])
            self.assertIn("SPATIALA_MEM_PROFILE", status["error"])
            self.assertFalse(list(Path(folder).rglob("*.glb")))

    def test_unprofiled_shape_oom_tracebacks(self):
        from runpod.server import _pipeline_oom_stage

        def decode_shape_slat(operation):
            try:
                operation()
            except MemoryError as error:
                raise RuntimeError("decoder failed") from error

        def flexible_dual_grid_to_mesh():
            raise MemoryError()

        def other():
            raise MemoryError()

        shape = types.FunctionType(decode_shape_slat.__code__, {"__name__": "trellis2.pipelines.trellis2_image_to_3d"})
        mesh = types.FunctionType(flexible_dual_grid_to_mesh.__code__, {"__name__": "o_voxel.convert.flexible_dual_grid"})
        for call, expected in ((lambda: shape(mesh), "8.shape_decode / flexible_dual_grid_to_mesh"),
                               (lambda: shape(other), "8.shape_decode"), (other, None)):
            with self.subTest(stage=expected):
                try:
                    call()
                except (MemoryError, RuntimeError) as exc:
                    _clear_oom_traceback_frames(exc)
                    self.assertEqual(_pipeline_oom_stage(exc), expected)
                else:
                    self.fail("Expected an allocation failure")
