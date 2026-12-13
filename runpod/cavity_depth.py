"""Validated orthographic cameras and read-only cavity evidence, in normalized GLB units."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import time
from typing import Annotated, Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import ndimage

if __package__:
    from .geometry_depth import DepthRaster, projection
    from pipeline.job_protocol import sha256_file, validate_glb
else:
    from geometry_depth import DepthRaster, projection
    from job_protocol import sha256_file, validate_glb

BUDGET = 256 * 1024**2
Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,30}$")]
Vector = Annotated[list[float], Field(min_length=3, max_length=3)]
Point = Annotated[list[int], Field(min_length=2, max_length=2)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Region(Strict):
    name: Name
    role: Literal["interior", "through", "rim", "housing", "control", "pinhole"]
    polygon: list[Point] = Field(min_length=3, max_length=32)
    # Depth at the crop origin and change per pixel in x and y.
    plane: Vector


class View(Strict):
    name: Name
    position: Vector
    focal: Vector
    up: Vector
    full_size: int = Field(ge=8, le=65536)
    parallel_scale: float = Field(gt=1e-6, le=10000)
    crop: list[int] = Field(min_length=4, max_length=4)
    near: float = Field(ge=0)
    far: float = Field(gt=0)
    erode: int = Field(ge=1, le=10)
    regions: list[Region] = Field(min_length=1, max_length=16)

    @property
    def size(self):
        x, y, right, bottom = self.crop
        return right-x, bottom-y

    @model_validator(mode="after")
    def check(self):
        w, h = self.size
        if not (0 < w <= 2048 and 0 < h <= 2048 and 0 <= min(self.crop)
                and max(self.crop) <= self.full_size and self.near < self.far):
            raise ValueError("Invalid crop or clip range")
        direction = np.subtract(self.focal, self.position)
        if (np.max(np.abs([self.position, self.focal, self.up])) > 1e6 or
                np.linalg.norm(direction) < 1e-8 or np.linalg.norm(np.cross(direction, self.up)) < 1e-8):
            raise ValueError("Degenerate camera")
        if len({r.name for r in self.regions}) != len(self.regions):
            raise ValueError("Duplicate region name")
        for r in self.regions:
            if r.name in ("file", "allow_pickle") or len({tuple(p) for p in r.polygon}) != len(r.polygon):
                raise ValueError("Reserved name or repeated polygon point")
            a, b, c = r.plane
            for x, y in r.polygon:
                if not (0 <= x < w and 0 <= y < h and self.near <= a+b*x+c*y <= self.far):
                    raise ValueError("Region or reference plane outside view")
        return self

    def matrix(self, space):
        return projection(space, self.model_dump())

    def masks(self):
        result = {}
        for r in self.regions:
            image = Image.new("1", self.size)
            ImageDraw.Draw(image).polygon(list(map(tuple, r.polygon)), fill=1)
            mask = ndimage.binary_erosion(np.asarray(image), iterations=self.erode,
                                          structure=np.ones((3, 3), bool))
            if not mask.any():
                raise ValueError("Empty eroded region")
            result[r.name] = mask
        return result


class Config(Strict):
    version: int
    thresholds: list[float] = Field(min_length=3, max_length=7)
    views: list[View] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def check(self):
        if self.version != 1 or self.thresholds != sorted(set(self.thresholds)) or self.thresholds[0] <= 0:
            raise ValueError("Expected v1 and increasing positive thresholds")
        if len({v.name for v in self.views}) != len(self.views):
            raise ValueError("Duplicate view name")
        pixels = [v.size[0]*v.size[1] for v in self.views]
        if sum(pixels) > 1024**2 or sum(n*len(v.regions) for n, v in zip(pixels, self.views)) > 8000000:
            raise ValueError("Excessive pixel budget")
        for view in self.views:
            view.masks()
        return self

    def digest(self):
        return hashlib.sha256(encode(self.model_dump())).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def measure(depth, second, mask, region, thresholds, pixel_size):
    y, x = np.nonzero(mask)
    a, b, c = region.plane
    relative = depth[mask] - (a+b*(x+.5)+c*(y+.5))
    valid = np.isfinite(relative)
    values = relative[valid]
    sensitivity = []
    for threshold in thresholds:
        recessed = valid & (relative > threshold)
        area = np.zeros_like(mask)
        area[mask] = recessed
        components, _ = ndimage.label(area)
        largest = int(np.bincount(components.ravel())[1:].max(initial=0))
        sensitivity.append(dict(threshold=threshold, shallow=float(np.mean(valid & ~recessed)),
                                recessed=float(recessed.mean()), largest_recess_px=largest,
                                largest_recess_area=largest * pixel_size**2))
    return dict(role=region.role, pixels=len(x), no_hit=float((~valid).mean()),
                second_hit=float(np.isfinite(second[mask]).mean()),
                relative_p05_p50_p95=np.percentile(values, [5, 50, 95]).tolist() if values.size else [],
                sensitivity=sensitivity)


def topology(triangles, matrix, view):
    """Weld exact positions on CPU for seam-invariant local edge incidence.

    Exclude edges cut by the camera window. Only closed, degree-two boundary
    components qualify as loops. This is local evidence, not a watertightness test.
    """
    if triangles is None:
        return {"skipped": "local triangle limit"}
    v, inv = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3)
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    projected = v @ matrix[:, :3].T + matrix[:, 3]
    w, h = view.size
    inside = ((projected > [1, 1, view.near]) & (projected < [w-1, h-1, view.far])).all(axis=1)
    keep = inside[edges].all(axis=1)
    boundary = edges[keep & (counts == 1)]
    graph = {}
    for a, b in boundary:
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    loops = []
    while graph:
        stack = [next(iter(graph))]
        closed = True
        length = 0.
        while stack:
            i = stack.pop()
            if i not in graph:
                continue
            adjacent = graph.pop(i)
            closed &= len(adjacent) == 2
            for j in adjacent:
                if j in graph:
                    length += float(np.linalg.norm(v[i]-v[j]))
                    stack.append(j)
        if closed:
            loops.append(length)
    return dict(boundary_edges=len(boundary), nonmanifold_edges=int((keep & (counts > 2)).sum()),
                loops=len(loops), largest_perimeters=sorted(loops, reverse=True)[:16])


def textured(mesh, hit, matrix):
    """Nearest texel of the GLB base color at each winning barycentric sample."""
    visual = mesh.visual
    uv = getattr(visual, "uv", None)
    texture = getattr(getattr(visual, "material", None), "baseColorTexture", None)
    if uv is None or texture is None:
        raise ValueError("No GLB base color texture or UVs")
    rgb = np.zeros((*hit.shape, 3), np.uint8)
    tex = np.asarray(texture.convert("RGB"))
    y, x = np.nonzero(hit >= 0)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    for start in range(0, len(y), 32768):
        row, col = y[start:start+32768], x[start:start+32768]
        ids = np.asarray(mesh.faces)[hit[row, col]]
        points = vertices[ids] @ matrix[:2, :3].T + matrix[:2, 3]
        p, q, r = points.transpose(1, 0, 2)
        delta = np.column_stack([col, row]) + .5 - p
        def det(a, b):
            return a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
        denom = det(q-p, r-p)
        u, v = det(delta, r-p)/denom, det(q-p, delta)/denom
        coords = (np.column_stack([1-u-v, u, v])[:, None, :] @ uv[ids])[:, 0]
        tx, ty = np.rint(np.clip(coords, 0, 1)*[tex.shape[1]-1, tex.shape[0]-1]).astype(int).T
        rgb[row, col] = tex[-1-ty, tx]
    return Image.fromarray(rgb)


def load_glb(path):
    import trimesh
    validate_glb(path)
    scene = trimesh.load(str(path), file_type="glb", force="scene", process=False)
    # dump applies each scene node's world matrix, including instanced geometry.
    meshes = list(scene.dump())
    if not meshes:
        raise ValueError("Empty GLB")
    return meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)


class CavityTrace:
    def __init__(self, directory, config, identity, raster=None, budget=BUDGET):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.config = config.model_copy(deep=True)
        self.raster = raster or DepthRaster()
        self.remaining = budget
        self.rows = []
        self.files = {}
        self.identity = dict(identity, config_sha256=config.digest(),
                             convention="GLB (x,z,-y) from upstream. Crop pixels at (x+.5,y+.5), depth along forward.")
        self.masks = [v.masks() for v in config.views]
        self.save("config.json", encode(config.model_dump()))
        for view, masks in zip(config.views, self.masks):
            self.arrays(view.name+"-masks.npz", **masks)
        self.save("identity.json", encode(dict(self.identity, matrices={
            v.name: {s: v.matrix(s).tolist() for s in ("upstream", "glb")} for v in config.views})))

    def save(self, name, data, *, report=False):
        # Only generated artifact names are accepted. Never follow an existing link.
        if not name or Path(name).name != name or ":" in name or "\\" in name:
            raise ValueError("Invalid artifact name")
        if len(data) > self.remaining - (0 if report else 2*1024**2):
            raise ValueError("Diagnostic storage limit")
        with (self.directory/name).open("xb") as f:
            f.write(data)
        self.remaining -= len(data)
        self.files[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    def arrays(self, name, **arrays):
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        self.save(name, buf.getvalue())

    def image(self, name, image):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        self.save(name, buf.getvalue())

    def snapshot(self, row, value, space="upstream", texture=False):
        if hasattr(value, "vertices"):
            vertices, faces = value.vertices, value.faces
        else:
            vertices, faces = value[:2]
        row.update(vertices=len(vertices), faces=len(faces), space=space, views={})
        views = [(v.matrix(space), *v.size, v.near, v.far) for v in self.config.views]
        layers = self.raster.layers(vertices, faces, views)
        for v, masks, (depth, second, hit, triangles, total) in zip(self.config.views, self.masks, layers, strict=True):
            prefix = f"{len(self.rows):02}-{row['stage']}-{v.name}"
            matrix = v.matrix(space)
            pixel = 2*v.parallel_scale/v.full_size
            stats = dict(hit_pixels=int(np.isfinite(depth).sum()), local_triangles=total,
                         topology=topology(triangles, matrix, v), regions={})
            row["views"][v.name] = stats
            if triangles is None:
                row.setdefault("incomplete", []).append(v.name+": local triangle limit")
            gray = np.uint8(np.clip((v.far-depth)/(v.far-v.near), 0, 1)*255)
            rgb = np.repeat(gray[..., None], 3, axis=2)
            rgb[~np.isfinite(depth)] = (135, 20, 95)
            overlay = Image.fromarray(rgb)
            draw = ImageDraw.Draw(overlay)
            for r in v.regions:
                mask = masks[r.name]
                stats["regions"][r.name] = measure(depth, second, mask, r, self.config.thresholds, pixel)
                color = (255, 170, 0) if r.role in ("interior", "through") else (0, 225, 255)
                draw.polygon(list(map(tuple, r.polygon)), outline=color, width=1)
                draw.text(r.polygon[0], r.name, fill=color, stroke_width=1, stroke_fill="black")
            self.image(prefix+".png", overlay)
            self.arrays(prefix+".npz", depth=depth, second=second,
                        **({} if triangles is None else {"triangles": triangles}))
            if texture:
                try:
                    self.image(prefix+"-texture.png", textured(value, hit, matrix))
                except ValueError as error:
                    row.setdefault("incomplete", []).append(str(error))
            self.save(prefix+".json", encode(stats))

    def capture(self, stage, fn, *args, **kw):
        start = time.monotonic()
        row = dict(stage=stage)
        self.rows.append(row)
        try:
            fn(row, *args, **kw)
        except Exception as error:
            row["skipped"] = str(error)[:300]
        row["capture_s"] = time.monotonic()-start
        return row

    def serialized(self, row, path):
        mesh = load_glb(path)
        row.update(sha256=sha256_file(path), bounds=mesh.bounds.tolist())
        self.snapshot(row, mesh, "glb", texture=True)

    def finish(self, expected):
        missing = sorted(set(expected)-{r["stage"] for r in self.rows})
        complete = not missing and not any("skipped" in r or "incomplete" in r for r in self.rows)
        report = dict(self.identity, missing=missing, complete=complete, stages=self.rows)
        self.save("report.json", encode(report), report=True)
        self.save("index.json", encode(self.files), report=True)
        return report


def main():
    """Trusted local paths only. The queue accepts inline Config data exclusively."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    config = Config.model_validate_json(args.config.read_bytes())
    trace = CavityTrace(args.output, config, {}, DepthRaster(args.library))
    trace.capture("serialized_glb", trace.serialized, args.glb)
    report = trace.finish(["serialized_glb"])
    print(trace.directory/"report.json")
    if not report["complete"]:
        raise SystemExit("Incomplete local capture. Check report.json for omissions.")


if __name__ == "__main__":
    main()
