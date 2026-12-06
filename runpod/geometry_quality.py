"""Conservative structural gate. Semantic quality requires reference review."""
class GeometryQualityError(RuntimeError):
    pass


def assess(stages, *, require_closed=False):
    """Do not infer that all boundary loops are unintended holes."""
    required = ("A_raw", "B_filled", "C_initial_simplify", "D_export_fill",
                "F_final_simplify", "G_glb")
    missing = [s for s in required if s not in stages]
    failures = ["missing stage " + s for s in missing]
    final = stages.get("G_glb", {})
    for key in ("invalid_faces", "nonfinite_vertices", "degenerate_faces",
                "duplicate_faces", "nonmanifold_edges", "inconsistent_winding_edges"):
        if key not in final:
            failures.append("missing final metric " + key)
        elif final[key]:
            failures.append(f"{key}={final[key]}")
    if not final.get("faces", 0):
        failures.append("empty final geometry")
    if require_closed and final.get("boundary_edges", 0):
        failures.append("open boundaries on explicitly closed object")
    return {"structural_pass": not failures, "failures": failures,
            "semantic_review_required": True,
            "quality_qualified": False,
            "limitations": "Topology and fixed-view rays cannot determine intended openings or unseen surface fidelity."}


def enforce(result):
    # This is intentionally a test-image review gate, not a production approval.
    if not result["structural_pass"]:
        raise GeometryQualityError("Structural geometry failure: " + "; ".join(result["failures"]))
    raise GeometryQualityError("Geometry review required: no approved matched reference; candidate quarantined")
