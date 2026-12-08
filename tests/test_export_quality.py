import os
import sys
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


class ExportQualityTests(unittest.TestCase):
    def test_loader_keeps_pretrained_residency_and_operations(self):
        from runpod.server import Trellis2Engine

        import torch

        tex = torch.nn.Linear(4, 4)
        shape = torch.nn.Linear(4, 4)
        features = torch.arange(4, dtype=torch.float32)
        with torch.no_grad():
            reference = tex(features)
        pipeline = SimpleNamespace(low_vram=False, cuda=Mock(),
                                   models={"tex_slat_decoder": tex, "shape_slat_decoder": shape})
        factory = SimpleNamespace(from_pretrained=Mock(return_value=pipeline))
        torch_stub = SimpleNamespace(cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda device: SimpleNamespace(
                name="NVIDIA L40", total_memory=48 * 1024**3,
            ),
        ))
        modules = {
            "torch": torch_stub,
            "o_voxel": SimpleNamespace(),
            "trellis2": SimpleNamespace(),
            "trellis2.pipelines": SimpleNamespace(Trellis2ImageTo3DPipeline=factory),
        }
        engine = Trellis2Engine()
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {
            "TRELLIS2_LEGACY_PROCESSING": "1", "TRELLIS2_LOW_VRAM": "1",
            "SPATIALA_MEMORY_ONLY": "0",
        }):
            engine._load_worker()
        self.assertEqual(engine.status, "ready")
        self.assertFalse(any(p.requires_grad for p in tex.parameters()))
        self.assertTrue(all(p.requires_grad for p in shape.parameters()))
        with torch.no_grad():
            self.assertTrue(torch.equal(reference.view(torch.uint8), tex(features).view(torch.uint8)))
        self.assertIs(engine._pipeline, pipeline)
        self.assertFalse(engine.low_vram)
        self.assertFalse(pipeline.low_vram)
        pipeline.cuda.assert_called_once_with()
        factory.from_pretrained.assert_called_once_with(engine.model_id)
        with torch.no_grad():
            shape_reference = shape(features).clone()
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {"SPATIALA_MEMORY_ONLY": "1"}):
            engine._load_worker()
        self.assertEqual(engine.status, "ready")
        self.assertTrue(all(p.requires_grad for p in shape.parameters()))
        with torch.no_grad():
            self.assertTrue(torch.equal(shape_reference.view(torch.uint8), shape(features).view(torch.uint8)))

    def test_inference_failure_keeps_the_requested_pipeline(self):
        from runpod.server import GenerationParams, Trellis2Engine

        engine = Trellis2Engine()
        engine.status = "ready"
        engine.gpu_name, engine.vram_gb = 'NVIDIA L40', 47.5
        engine._pipeline = SimpleNamespace(sparse_structure_sampler=Mock(), run=Mock(side_effect=RuntimeError("CUDA out of memory")))
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "mesh.glb"
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                engine.generate_glb(None, GenerationParams(pipeline_type="1536_cascade"), destination)
            self.assertFalse(destination.exists())
        self.assertEqual(engine._pipeline.run.call_count, 1)
        self.assertEqual(engine._pipeline.run.call_args.kwargs["pipeline_type"], "1536_cascade")

    def test_1536_exports_adaptive_mesh_with_material_recovery(self):
        from runpod.server import GenerationParams, Trellis2Engine

        engine = Trellis2Engine()
        engine.status = "ready"
        engine.gpu_name, engine.vram_gb = 'NVIDIA L40', 47.5
        mesh = SimpleNamespace(faces=[], vertices=[], coords=[], attrs=[], layout={},
                               voxel_size=1 / 1408, simplify=Mock())
        engine._pipeline = Mock()
        engine._pipeline.run.return_value = [mesh]
        exporter = Mock()
        exporter.return_value.export.side_effect = lambda path, **kw: Path(path).write_bytes(b'glb')
        engine._o_voxel = SimpleNamespace(postprocess=SimpleNamespace(to_glb=exporter))
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "mesh.glb"
            with self.assertLogs('trellis2.server', level='INFO') as logs:
                engine.generate_glb(None, GenerationParams(pipeline_type="1536_cascade"), output)
            self.assertEqual(output.read_bytes(), b'glb')
        self.assertTrue(any('Decoded resolution 1408,' in row for row in logs.output))
        engine._pipeline.run.assert_called_once_with(
            None, seed=42, preprocess_image=True, pipeline_type='1536_cascade')
        mesh.simplify.assert_called_once_with(16_777_216)
        self.assertEqual(exporter.call_args.kwargs['voxel_size'], 1 / 1408)
        self.assertIs(exporter.call_args.kwargs['check_material_support'], True)

    def test_lower_resolution_routes_keep_upstream_token_budget_and_sampler(self):
        from runpod.server import GenerationParams, Trellis2Engine

        for pipeline in ('512', '1024', '1024_cascade'):
            with self.subTest(pipeline=pipeline), tempfile.TemporaryDirectory() as folder:
                engine = Trellis2Engine()
                engine.status, engine.gpu_name, engine.vram_gb = 'ready', 'NVIDIA GeForce RTX 4090', 23.5
                mesh = SimpleNamespace(vertices=[], faces=[], coords=[], attrs=[], layout={},
                                       voxel_size=1 / 1024, simplify=Mock())
                engine._pipeline = Mock()
                engine._pipeline.run.return_value = [mesh]
                exporter = Mock()
                exporter.return_value.export.side_effect = lambda path, **kw: Path(path).write_bytes(b'glb')
                engine._o_voxel = SimpleNamespace(postprocess=SimpleNamespace(to_glb=exporter))
                engine.generate_glb(None, GenerationParams(pipeline_type=pipeline), Path(folder) / 'mesh.glb')
                engine._pipeline.run.assert_called_once_with(
                    None, seed=42, preprocess_image=True, pipeline_type=pipeline)
                self.assertNotIn('check_material_support', exporter.call_args.kwargs)

    def test_default_worker_runs_upstream_generation_and_export(self):
        from runpod.server import GenerationParams, Trellis2Engine

        mesh = SimpleNamespace(faces=[(0, 1, 2)], vertices=[], coords=[], attrs=[],
                               layout={}, voxel_size=1 / 1536, simplify=Mock())
        def simplify(target):
            mesh.vertices = ["moved vertex"]
            mesh.faces = [(2, 1, 0)]
        mesh.simplify.side_effect = simplify
        engine = Trellis2Engine()
        engine.low_vram = True
        engine.status = "ready"
        engine._pipeline = Mock()
        engine._pipeline.models = {}
        engine._pipeline.run.return_value = [mesh]
        engine._o_voxel = SimpleNamespace(postprocess=SimpleNamespace(to_glb=Mock()))
        exporter = engine._o_voxel.postprocess.to_glb
        exporter.return_value.export.side_effect = lambda path, **kw: Path(path).write_bytes(b"glb")
        stages = []
        with patch.dict(os.environ, {"TRELLIS2_TEXTURE_STEPS": "25", "TRELLIS2_MAX_NUM_TOKENS": "81920"}), tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mesh.glb"
            engine.generate_glb(None, GenerationParams(pipeline_type="1536_cascade", decimation_target=2_000_000,
                                                       texture_size=4096),
                                path, on_stage=stages.append)
            self.assertEqual(path.read_bytes(), b"glb")
        engine._pipeline.run.assert_called_once_with(
            None, seed=42, preprocess_image=True, pipeline_type="1536_cascade"
        )
        engine._pipeline.decode_shape_slat.assert_not_called()
        mesh.simplify.assert_called_once_with(16_777_216)
        exporter.assert_called_once_with(
            vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
            coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=2_000_000, texture_size=4096,
            remesh=True, remesh_band=1.0, remesh_project=0.0, verbose=True, check_material_support=True,
        )
        self.assertEqual(stages, ["diffusion_inference", "simplifying_mesh",
                                  "baking_textures", "exporting_glb"])


    def test_vanilla_export_keeps_original_geometry_arguments(self):
        from runpod.server import GenerationParams, Trellis2Engine
        engine = Trellis2Engine()
        engine.status, engine.gpu_name, engine.vram_gb = 'ready', 'NVIDIA L40', 47.5
        mesh = SimpleNamespace(vertices=[], faces=[], coords=[], attrs=[], layout={},
                               voxel_size=1/1408, simplify=Mock())
        engine._pipeline = Mock()
        engine._pipeline.run.return_value = [mesh]
        stock = Mock()
        stock.return_value.export.side_effect = lambda path, **kw: Path(path).write_bytes(b'glb')
        recovered = Mock()
        engine._o_voxel = SimpleNamespace(postprocess=SimpleNamespace(to_glb=recovered))
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"SPATIALA_VANILLA_EXPORT":"1"}), patch.dict(sys.modules, {"o_voxel.postprocess_upstream": SimpleNamespace(to_glb=stock)}):
            engine.generate_glb(None, GenerationParams(pipeline_type="1536_cascade"), Path(folder)/"mesh.glb")
        engine._pipeline.run.assert_called_once_with(None, seed=42, preprocess_image=True, pipeline_type="1536_cascade")
        mesh.simplify.assert_called_once_with(16_777_216)
        recovered.assert_not_called()
        self.assertNotIn("check_material_support",stock.call_args.kwargs)
        self.assertIs(stock.call_args.kwargs["vertices"],mesh.vertices)
        self.assertIs(stock.call_args.kwargs["faces"],mesh.faces)
        self.assertEqual(stock.call_args.kwargs["voxel_size"],1/1408)
        self.assertTrue(stock.call_args.kwargs["remesh"])
        self.assertEqual(stock.call_args.kwargs["remesh_band"],1.0)
        self.assertEqual(stock.call_args.kwargs["remesh_project"],0.0)
