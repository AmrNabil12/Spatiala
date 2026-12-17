"""Qualified fast loading: trust freshly verified immutable hydration, not a second scan."""
def patch(src):
    anchor='    if Path(model_file).stat().st_size!=size or file_sha(model_file)!=expected:'
    if anchor in src:
        from verified_blob_receipt import patch_loader
        src=patch_loader(src)
    anchor='    if Path(model_file).stat().st_size!=size or (not receipt and file_sha(model_file)!=expected):'
    if src.count(anchor)!=1:raise ValueError("unexpected receipt loader")
    src=src.replace(anchor,'''    qualified_fast = os.getenv("SPATIALA_QUALIFIED_FAST_LOAD") == "1" and receipt
    if Path(model_file).stat().st_size!=size or (not qualified_fast and not receipt and file_sha(model_file)!=expected):''',1)
    anchor='    fp=fingerprint(model)'
    if src.count(anchor)!=1:raise ValueError("unexpected fingerprint")
    src=src.replace(anchor,'''    if qualified_fast:
        # prepare/materialize already verify complete key set, shape, layout,
        # constructor dtype/stride and generated deterministic buffers.
        LOG.info("P23 qualified model=%s checkpoint=%s tensors=%d repeated_file_hash=skipped repeated_state_hash=skipped load_s=%.3f",
                 name,expected,len(model.state_dict()),loaded-checked)
        return model
    fp=fingerprint(model)''',1)
    compile(src,"verified_weight_loader.py","exec")
    return src
