import copy
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from runpod.cavity_depth import Config, CavityTrace, DepthRaster, measure, topology, load_glb
from runpod.cavity_probe import Observer
from runpod.queue_handler import QueueWorker

ROOT = Path(__file__).resolve().parents[1]


def config():
    return Config.model_validate(dict(version=1, thresholds=[.1, .2, .3], views=[dict(
        name="front", position=[0, 0, -2], focal=[0, 0, 0], up=[0, 1, 0],
        full_size=64, parallel_scale=1, crop=[0, 0, 64, 64], near=1., far=3., erode=1,
        regions=[dict(name="hole", role="interior", polygon=[[21, 21], [42, 21], [42, 42], [21, 42]],
                      plane=[2, 0, 0])])]))


def socket(back=None, width=.4, height=.4, missing=False):
    # Four quads per ring, separate vertices on every seam. Front + side walls.
    def ring(w, h, z):
        return [(-w, -h, z), (w, -h, z), (w, h, z), (-w, h, z)]
    outer, opening, rear = ring(1, 1, 0), ring(width, height, 0), ring(width, height, .5)
    vertices, faces = [], []
    def quad(a, b, c, d):
        n = len(vertices)
        vertices.extend([a, b, c, d])
        faces.extend([[n, n+1, n+2], [n, n+2, n+3]])
    for i in range(4):
        j = (i+1) % 4
        if i or not missing:
            quad(outer[i], outer[j], opening[j], opening[i])
        if back != 0:
            quad(opening[i], opening[j], rear[j], rear[i])
    if back is not None:
        quad(*ring(width, height, back))
    return np.asarray(vertices, np.float32), np.asarray(faces, np.int64)


class ValidationTests(unittest.TestCase):
    def test_config_is_strict_bounded_and_per_job(self):
        base = config().model_dump()
        for change in ({"name": "../escape"}, {"name": "C:bad"}, {"up": [0, 0, 1]},
                       {"position": [0, 0, 0]}, {"crop": [0, 0, 5000, 64]}, {"file": "x"},
                       {"near": float("nan")}, {"far": 1.5}, {"regions": []}, {"erode": 42}):
            data = copy.deepcopy(base)
            data["views"][0].update(change)
            with self.assertRaises(ValueError):
                Config.model_validate(data)
        for kw in (dict(version=2), dict(version=True), dict(thresholds=[2, 1, 3]),
                   dict(views=base["views"]*2), dict(callback="eval")):
            with self.assertRaises(ValueError):
                Config.model_validate({**base, **kw})
        c = config()
        second = config()
        second.views[0].up[1] *= -1
        self.assertNotEqual(c.digest(), second.digest())
        self.assertEqual(c.digest(), Config.model_validate_json(c.model_dump_json()).digest())

    def test_deployment_spec_isolated_and_preserves_settings(self):
        from tools.cavity_test1 import endpoint_spec, PRODUCTION, VOLUME, IMAGE
        source = dict(id=PRODUCTION, type="QUEUE", disk=64, gpu=dict(count=1, pools=["ADA_48"]),
                      env=dict(SPATIALA_VOLUME_QUOTA_BYTES="50000000000", API_KEY="never-copy",
                               SPATIALA_DUAL_GRID_ROI="1", SPATIALA_MEM_PROFILE="1"),
                      networkVolumes=[VOLUME])
        original = copy.deepcopy(source)
        spec = endpoint_spec(source, "a"*40)
        self.assertEqual(source, original)
        self.assertNotIn("API_KEY", spec["env"])
        self.assertEqual(spec["image"], IMAGE+"a"*40)
        self.assertEqual(spec["env"]["commit_id"], "a"*40)
        for name in ("SPATIALA_CAVITY_TRACE", "SPATIALA_MEMORY_ONLY", "SPATIALA_1536_SPARSE_SDPA"):
            self.assertEqual(spec["env"][name], "1")
        for name in ("SPATIALA_DUAL_GRID_ROI", "SPATIALA_MEM_PROFILE", "SPATIALA_VANILLA_EXPORT"):
            self.assertEqual(spec["env"][name], "0")

    def test_queue_opt_in_only(self):
        worker = QueueWorker()
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "disabled"):
                worker({"input": {"cavity": config().model_dump()}})
        with patch.dict(os.environ, {"SPATIALA_CAVITY_TRACE": "1"}):
            with self.assertRaises(ValueError):
                worker({"input": {"cavity": {"path": "arbitrary"}}})

    def test_incomplete_and_storage_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = CavityTrace(Path(tmp)/"profile", config(), {}, raster=Mock(), budget=3*1024**2)
            with self.assertRaises(ValueError):
                trace.save("../escape", b"")
            with self.assertRaises(ValueError):
                trace.save("large", bytes(1024**2))
            mesh = SimpleNamespace(num_faces=9000000, num_vertices=4)
            row = Observer(trace, None).native("large_mesh", mesh)
            self.assertIn("96 MiB", row["skipped"])
            report = trace.finish(["large_mesh", "after_export_fill"])
            self.assertFalse(report["complete"])
            self.assertEqual(report["missing"], ["after_export_fill"])

    def test_scene_transform_and_instances(self):
        import trimesh
        scene = trimesh.Scene()
        for x in (1, 4):
            scene.add_geometry(trimesh.creation.box(), transform=trimesh.transformations.translation_matrix([x, 0, 0]))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"scene.glb"
            scene.export(str(path))
            mesh = load_glb(path)
            np.testing.assert_allclose(mesh.bounds[:, 0], [.5, 4.5])


@unittest.skipUnless(shutil.which("g++"), "CPU compiler required")
class RasterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name)/"libgeometry_depth.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
                        str(ROOT/"runpod/geometry_depth.cpp"), "-o", str(path)], check=True)
        cls.raster = DepthRaster(path)

    @classmethod
    def tearDownClass(cls):
        if sys.platform == "win32":
            import _ctypes
            _ctypes.FreeLibrary(cls.raster.lib._handle)
        cls.tmp.cleanup()

    def layers(self, mesh):
        view = config().views[0]
        return next(self.raster.layers(*mesh, [(view.matrix("glb"), 64, 64, 1., 3.)]))

    def test_sockets_slots_pinhole_and_rim(self):
        c = config()
        v = c.views[0]
        mask = v.masks()["hole"]
        for back, metric in ((0, "shallow"), (.5, "recessed"), (None, "no_hit")):
            mesh = socket(back)
            first, second, _, local, _ = self.layers(mesh)
            stats = measure(first, second, mask, v.regions[0], c.thresholds, 1/32)
            if metric == "no_hit":
                self.assertEqual(stats["no_hit"], 1)
            else:
                self.assertEqual(stats["sensitivity"][1][metric], 1)
            self.assertEqual(topology(local, v.matrix("glb"), v)["loops"], int(back is None))
            np.testing.assert_equal(first, self.layers((mesh[0], mesh[1][::-1, ::-1]))[0])
        self.assertEqual(np.isinf(self.layers(socket(width=.04, height=.04))[0]).sum(), 4)
        narrow = self.layers(socket(.5, height=.05))[0]
        self.assertEqual(np.sum(narrow > 2.3), 104)
        missing = self.layers(socket(.5, missing=True))[0]
        self.assertTrue(np.isinf(missing).any())
        np.testing.assert_allclose(missing[mask], 2.5)

    def test_multihit_clip_and_camera_basis(self):
        v = config().views[0]
        point = np.array([.25, .3, -.4, 1])
        np.testing.assert_allclose(v.matrix("upstream")@point, v.matrix("glb")@[.25, -.4, -.3, 1])
        vertices, faces = socket(0)
        mesh = (np.vstack((vertices, vertices+[0, 0, .5])), np.vstack((faces, faces+len(vertices))))
        views = [(v.matrix("glb"), 64, 64, 1, 3), (v.matrix("glb"), 64, 64, 2.1, 3)]
        a, b = self.raster.layers(*mesh, views)
        self.assertEqual((a[0][32, 32], a[1][32, 32], b[0][32, 32]), (2, 2.5, 2.5))
        self.assertTrue(np.isinf(b[1][32, 32]))
        real = Config.model_validate_json((ROOT/"runpod/motherboard.json").read_bytes())
        self.assertEqual(len(real.views), 3)
        for camera in real.views:
            center = camera.matrix("glb")@[*camera.focal, 1]
            np.testing.assert_allclose(center[:2], camera.full_size/2-np.array(camera.crop[:2]))
            self.assertAlmostEqual(center[2], np.linalg.norm(np.subtract(camera.focal, camera.position)))

    def test_actual_nested_wrappers_restore_and_preserve_rng(self):
        class Mesh:
            def __init__(self):
                self.vertices, self.faces = socket()
            def fill_holes(self):
                self.vertices, self.faces = socket(0)
                return "original"
        class Cu:
            reads = 0
            def init(self, vertices, faces):
                self.data = vertices, faces
                self.num_vertices, self.num_faces = len(vertices), len(faces)
                self.cu_mesh = self
            def spatiala_host_rows(self, faces, start, rows):
                return torch.tensor(self.data[int(faces)][start:start+rows])
            def fill_holes(self, max_hole_perimeter):
                self.data = socket(.5)
            def read(self):
                self.reads += 1
                return self.data
            def simplify(self, target):
                self.data = socket()
                self.num_vertices, self.num_faces = map(len, self.data)
            def remove_degenerate_faces(self):
                self.data = socket(.5)
                self.num_vertices, self.num_faces = map(len, self.data)
            def uv_unwrap(self):
                self.remove_degenerate_faces()
                return self.read()
        cu = Cu()
        mesh = Mesh()
        decoder = SimpleNamespace(upsample=lambda x: x, flexible_dual_grid_to_mesh=lambda *a, **kw: socket())
        remesh = SimpleNamespace(remesh_narrow_band_dc=lambda v, f, **kw: (v, f))
        p = SimpleNamespace(models={"shape_slat_decoder": decoder}, preprocess_image=lambda x: x.crop((0, 0, 3, 3)),
                            get_cond=lambda x, n: {"cond": torch.ones(2, 2)},
                            sample_sparse_structure=lambda x, n: torch.ones(4, 4, dtype=torch.int32),
                            sample_shape_slat_cascade=lambda x: (decoder.upsample(x), 1536))
        originals = (Cu.read, Mesh.fill_holes, Image.Image.crop, p.preprocess_image, decoder.upsample)
        def export():
            cu.init(*socket(0))
            cu.fill_holes(max_hole_perimeter=.03)
            cu.init(*remesh.remesh_narrow_band_dc(*cu.read(), resolution=1536, band=1., project_back=0.))
            cu.simplify(2)
            return cu.uv_unwrap()
        rng, np_rng = torch.get_rng_state(), np.random.get_state()
        with tempfile.TemporaryDirectory() as root:
            cfg = config()
            cfg.views[0].position = [0, -2, 0]
            cfg.views[0].up = [0, 0, -1]
            trace = CavityTrace(Path(root)/"profile", cfg, {}, self.raster)
            obs = Observer(trace, None)
            with self.assertRaisesRegex(RuntimeError, "original failure"), ExitStack() as cleanup:
                obs.install(cleanup, p, Mesh, Cu, remesh, decoder)
                p.preprocess_image(Image.new("RGB", (4, 4)))
                p.get_cond(None, 512)
                coords = p.sample_sparse_structure(None, 32)
                latent = SimpleNamespace(coords=coords, feats=torch.ones(4, 3))
                p.sample_shape_slat_cascade(latent)
                decoder.flexible_dual_grid_to_mesh(coords[:, 1:], *[latent.feats]*3, grid_size=1536)
                self.assertEqual(mesh.fill_holes(), "original")
                out = obs.call("9.to_glb", export)
                self.assertIs(out, cu.data)
                self.assertEqual(cu.reads, 2)
                obs.call("9.to_glb", Mock(side_effect=RuntimeError("original failure")))
            self.assertEqual(originals, (Cu.read, Mesh.fill_holes, Image.Image.crop, p.preprocess_image, decoder.upsample))
            data = {r["stage"]: r for r in trace.rows}
            self.assertEqual([r for r in trace.rows if "skipped" in r], [])
            self.assertEqual(data["before_export_fill"]["faces"], 10)
            self.assertEqual(data["after_export_fill"]["faces"], 18)
            self.assertEqual(data["before_decoder_fill"]["faces"], 16)
            self.assertEqual(data["after_decoder_fill"]["faces"], 10)
            self.assertEqual(data["before_remove_degenerate_faces"]["faces"], 16)
            self.assertEqual(data["after_remove_degenerate_faces"]["faces"], 18)
            self.assertEqual(data["shape_high"]["decoded_resolution"], 1536)
            self.assertEqual(obs.crops[0]["box"], [0., 0., 3., 3.])
            def depth(stage):
                with np.load(next(trace.directory.glob("*-"+stage+"-front.npz"))) as z:
                    return z["depth"]
            self.assertFalse(np.array_equal(depth("before_export_fill"), depth("after_export_fill")))
            np.testing.assert_array_equal(depth("after_export_fill"), depth("before_remesh"))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        np.testing.assert_array_equal(np_rng[1], np.random.get_state()[1])
