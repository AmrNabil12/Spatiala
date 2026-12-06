"""Fail-closed geometry audit hooks on already pinned/patched runtime sources."""
from pathlib import Path

def once(source,old,new):
    if source.count(old)!=1:
        raise ValueError("Unexpected geometry audit anchor: "+old[:100])
    return source.replace(old,new,1)

def patch_pipeline(source):
    source=once(source,"        meshes, subs = self.decode_shape_slat(shape_slat, resolution)",
        """        meshes, subs = self.decode_shape_slat(shape_slat, resolution)
        from geometry_audit import capture as _geometry_capture, record as _geometry_record
        _geometry_record("geometry_resolution", resolution)
        for m in meshes:
            _geometry_capture("A_raw", m.vertices, m.faces)""")
    return once(source,"            m.fill_holes()",
        """            m.fill_holes()
            _geometry_capture("B_filled", m.vertices, m.faces)""")

def patch_export(source):
    source=once(source,"    # Initialize CUDA mesh handler\n    mesh = cumesh.CuMesh()\n    mesh.init(vertices, faces)\n    \n    # --- Initial Mesh Cleaning ---\n    # Fills holes as much as we can before processing\n    mesh.fill_holes(max_hole_perimeter=3e-2)\n    if verbose:\n        print(f\"After filling holes: {mesh.num_vertices} vertices, {mesh.num_faces} faces\")\n    vertices, faces = mesh.read()",
        """    from direct_remesh import direct_enabled as _direct_geometry
    mesh = cumesh.CuMesh()
    if not _direct_geometry():
        mesh.init(vertices, faces)
        mesh.fill_holes(max_hole_perimeter=3e-2)
        if verbose:
            print(f"After filling holes: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
        vertices, faces = mesh.read()
    elif not remesh:
        raise ValueError("Direct geometry mode requires remesh")
    # Direct mode already has the pipeline's original filled and cleaned mesh.
    # Do not keep a second CuMesh copy or perform another hole-fill pass.""")
    source=once(source,"    # Build BVH for the current mesh to guide remeshing",
        """    from geometry_audit import capture as _geometry_capture
    from geometry_guard import enabled as _preserve_geometry, native_guard as _geometry_budget
    _geometry_capture("D_export_fill", vertices, faces)
    if _preserve_geometry():
        torch.cuda.empty_cache()
        _geometry_budget()
    # Build BVH for the current mesh to guide remeshing""")
    source=once(source,'    bvh = cumesh.cuBVH(vertices, faces)',"""    if _direct_geometry():
        from direct_remesh import build_reference
        bvh = build_reference(vertices, faces)
    else:
        bvh = cumesh.cuBVH(vertices, faces)
    if _preserve_geometry():
        _geometry_budget()""")
    source=once(source,"        mesh.init(*cumesh.remeshing.remesh_narrow_band_dc(",
        """        if _direct_geometry():
            from direct_remesh import guarded_remesh as _remesher
        else:
            _remesher = cumesh.remeshing.remesh_narrow_band_dc
        mesh.init(*_remesher(""")
    source=once(source,'        if verbose:\n            print(f"After remeshing: {mesh.num_vertices} vertices, {mesh.num_faces} faces")',
        """        if _preserve_geometry():
            _geometry_budget()
        from geometry_audit import enabled as _geometry_enabled
        if _geometry_enabled() and not _direct_geometry():
            _av, _af = mesh.read()
            _geometry_capture("E_remesh", _av, _af)
            del _av, _af
        if verbose:
            print(f"After remeshing: {mesh.num_vertices} vertices, {mesh.num_faces} faces")""")
    source=once(source,"        # Simplify and clean the remeshed result (similar logic to above)\n        mesh.simplify(decimation_target, verbose=verbose)",
        """        # Simplify and clean the remeshed result (similar logic to above)
        from geometry_guard import simplify_candidate as _quality_simplify
        if _preserve_geometry():
            _quality_simplify(mesh, decimation_target, "final")
        else:
            mesh.simplify(decimation_target, verbose=verbose)""")
    return once(source,"    # --- UV Parameterization ---",
        """    from geometry_guard import enabled as _preserve_geometry, final_cleanup as _quality_cleanup
    if _preserve_geometry():
        _quality_cleanup(mesh)
    from geometry_audit import enabled as _geometry_enabled
    if _geometry_enabled():
        _av, _af = mesh.read()
        _geometry_capture("F_final_simplify", _av, _af)
        del _av, _af
    from geometry_audit import release_remesh_review_bvh
    release_remesh_review_bvh()
    # --- UV Parameterization ---""")

if __name__=="__main__":
    import sys
    for name,patch in zip(sys.argv[1:],(patch_pipeline,patch_export),strict=True):
        p=Path(name)
        p.write_text(patch(p.read_text(encoding="utf-8")),encoding="utf-8")
