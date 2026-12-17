"""Verified P41 source selection and timing instrumentation. No new algorithms."""
import os,sys,textwrap,ast,subprocess,shutil,hashlib,importlib.metadata
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from texture_export_candidate import patch as p30
BASE="72e05c6e1e433590ab62038c7a6422c0e27eccf3"
def one(s,a,b):
    if s.count(a)!=1:raise ValueError("unexpected P41 anchor: "+a[:120])
    return s.replace(a,b,1)
def checked(s,path):
    compile(s,str(path),"exec");return s
def wrap_block(s,start,end,label,indent=4):
    a=s.index(start);b=s.index(end,a)
    body=s[a:b]
    assert body.startswith(" "*indent)
    replacement=" "*indent+'with _p41_span("'+label+'"):\n'+''.join("    "+l if l.strip() else l for l in body.splitlines(keepends=True))
    return s[:a]+replacement+s[b:]
def patch_server(s):
    # Stage profiles are applied inside the existing GPU lock and outside
    # pipeline calls, with existing timing/attention/texture seed wrappers retained.
    anchor='                    with sparse_structure_attention(self._pipeline, params.pipeline_type, enabled=use_sparse_sdpa), \\\n'
    s=one(s,anchor,'                    from p41_stage_profiles import pipeline_profiles\n                    with pipeline_profiles(self._pipeline, params.pipeline_type), \\\n'+anchor.replace("with sparse_structure_attention","     sparse_structure_attention"))
    anchor='            call("simplifying_mesh", mesh.simplify, 16_777_216)'
    s=one(s,anchor,'            from p41_stage_profiles import stage as _p41_stage, png_timing\n            with _p41_stage(pipeline_type,"simplifying_mesh"):\n    '+anchor)
    a=s.index('            glb = call("9.to_glb", exporter,')
    b=s.index('            emit("exporting_glb")',a)
    s=s[:a]+'            with _p41_stage(pipeline_type,"exporter"):\n'+textwrap.indent(s[a:b],"    ")+s[b:]
    a='            call("exporting_glb", glb.export, str(temporary), extension_webp=params.extension_webp)'
    s=one(s,a,'            with png_timing():\n    '+a)
    return checked(s,"server.py")
def patch_queue(s):
    anchor='        with ExitStack() as cleanup:\n            try:\n                from cumesh import CuMesh'
    s=one(s,anchor,'        from p41_stage_profiles import capture\n        with ExitStack() as cleanup:\n            cleanup.enter_context(capture(self))\n            try:\n                from cumesh import CuMesh')
    anchor='"warnings": self.warnings, "gpu":'
    s=one(s,anchor,'"p41_profiles": getattr(self,"p41_profiles",[]),\n            "warnings": self.warnings, "gpu":')
    anchor='"SPATIALA_NORMALIZED_KV_CACHE")'
    s=one(s,anchor,anchor[:-1]+', "SPATIALA_P41_BEST_STAGES")')
    return checked(s,"queue_handler.py")
def restore_exporter(raw,stock):
    if p30(stock)!=raw:raise ValueError("inherited P30 exporter differs from reconstructed P26")
    if "extend_uv_padding(mask, base_color, metallic, roughness, alpha)" not in stock:raise ValueError("quality padding missing")
    return stock
def patch_exporter(s):
    s=one(s,"from typing import *\n","from typing import *\nfrom p41_stage_profiles import span as _p41_span\n")
    # Non-overlapping host timing blocks. No synchronization, no tensor copies,
    # preserve statement order and exact native calls.
    for start,end,label in (
        ("    vertices = vertices.cuda()\n","    # Build BVH for the current mesh","mesh_initial_cleanup"),
        ("    bvh = cumesh.cuBVH(vertices, faces)\n","    if use_tqdm:\n        pbar.update(1)\n    if verbose:\n        print(\"Done\")","bvh_build"),
        ("    if not remesh:\n","    if use_tqdm:\n        pbar.update(1)\n    if verbose:\n        print(\"Done\")","remesh_and_cleanup"),
        ("    out_vertices, out_faces, out_uvs, out_vmaps = mesh.uv_unwrap(","    if use_tqdm:\n        pbar.update(1)\n    if verbose:\n        print(\"Done\")","uv_and_normals"),
        ("    ctx = dr.RasterizeCudaContext()\n","    # Mask of valid pixels in texture","rasterization"),
        ("    mask = rast[0, ..., 3] > 0\n","    # Map these positions back","raster_interpolation"),
        ("    _, face_id, uvw = bvh.unsigned_distance(","    if check_material_support:","bvh_query"),
        ("    if check_material_support:\n","    if use_tqdm:\n        pbar.update(1)\n    if verbose:\n        print(\"Done\")","material_sampling"),
        ("    mask = mask.cpu().numpy()\n","    # Pad from covered surface samples","material_host_transfer"),
        ("    extend_uv_padding(mask, base_color, metallic, roughness, alpha)\n","    # Create PBR material","uv_padding"),
        ("    material = trimesh.visual.material.PBRMaterial(","    # --- Coordinate System Conversion","material_construction"),
        ("    vertices_np = out_vertices.cpu().numpy()\n","    textured_mesh = trimesh.Trimesh(","mesh_host_transfer"),
        ("    textured_mesh = trimesh.Trimesh(","    if use_tqdm:\n        pbar.update(1)\n        pbar.close()","trimesh_construction"),
    ):
        s=wrap_block(s,start,end,label)
    return checked(s,"postprocess.py")
def patch_material(s):
    s=one(s,"import torch\n","import torch\nfrom p41_stage_profiles import timed as _p41_timed\n")
    for a,b in (
        ("indices, weights = kernels.cuda.hashmap_build_grid_sample_3d_trilinear_neighbor_map_weight(","indices, weights = _p41_timed('material_neighbor_map', kernels.cuda.hashmap_build_grid_sample_3d_trilinear_neighbor_map_weight,"),
        ("values = kernels.triton.indice_weighed_sum_fwd(","values = _p41_timed('material_weighted_sum', kernels.triton.indice_weighed_sum_fwd,"),
        ("recovered, supported = _retry_surface(","recovered, supported = _p41_timed('material_surface_retry', _retry_surface,"),
        ("rows = _nearest_local(points[remaining_rows], lookup)","rows = _p41_timed('material_nearest_local', _nearest_local, points[remaining_rows], lookup)"),
        ("rows[retry] = _nearest_local(surface[remaining_rows[retry]], lookup)","rows[retry] = _p41_timed('material_nearest_local', _nearest_local, surface[remaining_rows[retry]], lookup)"),
        ("donors, distances = _nearest_occupied(anchors.reshape(-1, 3), coords)","donors, distances = _p41_timed('material_nearest_occupied', _nearest_occupied, anchors.reshape(-1, 3), coords)"),
    ):s=one(s,a,b)
    return checked(s,"material_support.py")
def patch_flex(s):
    # P34 originally selected at import time. Keep the exact two bodies and
    # decorators, route the existing call site per stage instead. The canonical
    # stock cache supplies the same tile configs as the inherited module.
    a=s.index("if os.getenv('SPATIALA_FLEX_LOOP_HOIST')=='1':\n")
    b=s.index("\n\ndef sparse_submanifold_conv_fwd_masked_implicit_gemm(",a)
    old=s[a:b]
    first,second=old.split("\nelse:\n",1)
    candidate=textwrap.dedent(first.split("\n",1)[1]).strip("\n")
    stock=textwrap.dedent(second).strip("\n")
    name="sparse_submanifold_conv_fwd_masked_implicit_gemm_kernel"
    if candidate.count("def "+name+"(")!=1 or stock.count("def "+name+"(")!=1:raise ValueError("unexpected P34 guarded kernel")
    new=candidate+"\n_p41_hoisted_kernel = "+name+"\n\n"+stock+"\n"
    s=s[:a]+new+s[b:]
    anchor="    "+name+"[grid](\n"
    s=one(s,anchor,"    selected = "+name+"\n    if os.getenv('SPATIALA_FLEX_LOOP_HOIST')=='1':\n        _p41_hoisted_kernel.cache = selected.cache\n        selected = _p41_hoisted_kernel\n    selected[grid](\n")
    return checked(s,"flex_masked.py")
def run():
    if os.getenv("SPATIALA_REVISION")!=BASE:raise ValueError("wrong base image")
    app=Path("/app")
    o=Path(importlib.metadata.distribution("o-voxel").locate_file("o_voxel/postprocess.py"))
    flex=Path(importlib.metadata.distribution("flex_gemm").locate_file("flex_gemm/kernels/triton/spconv/sparse_submanifold_conv_fwd_masked_implicit_gemm.py"))
    stock=(HERE/"o_voxel/postprocess.py").read_text()
    plan={app/"server.py":patch_server((app/"server.py").read_text()),
          app/"queue_handler.py":patch_queue((app/"queue_handler.py").read_text()),
          app/"material_support.py":patch_material((app/"material_support.py").read_text()),
          o:patch_exporter(restore_exporter(o.read_text(),stock)),
          flex:patch_flex(flex.read_text())}
    package=Path(importlib.metadata.distribution("cumesh").locate_file("cumesh"))
    prior=list((app/"xatlas-p26").glob("_cumesh_xatlas*.so"))
    installed=list(package.glob("_cumesh_xatlas*.so"))
    if len(prior)!=1 or len(installed)!=1 or prior[0].name!=installed[0].name:raise ValueError("P26 xatlas backup not available")
    for p,s in plan.items():p.write_text(s)
    shutil.copy2(HERE/"p41_stage_profiles.py",app/"p41_stage_profiles.py")
    backup=app/"xatlas-p39";backup.mkdir(exist_ok=True)
    shutil.copy2(installed[0],backup/installed[0].name)
    shutil.copy2(prior[0],installed[0])
    assert prior[0].read_bytes()==installed[0].read_bytes()
    print("P41 restored exact P26 xatlas binary sha256="+hashlib.sha256(installed[0].read_bytes()).hexdigest(),flush=True)
    print("P41 restored P26 material exporter, retained native P29/P38 binaries, selected P34 per stage; no CUDA rebuild",flush=True)
if __name__=="__main__":run()
