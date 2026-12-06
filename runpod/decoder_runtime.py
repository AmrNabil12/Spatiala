"""Apply fail-closed inference-only patches to the runtime copy, not vendor sources."""
import hashlib
from pathlib import Path

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unexpected decoder runtime anchor: " + old[:100])
    return source.replace(old, new, 1)

def patch_decoder(source):
    raw = source.encode()
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != "b9902a155a8a85c5c616a4503be92f43f6fdde27":
        raise ValueError("Unexpected pinned sparse VAE source")
    source = replace_once(source, "from ...modules.norm import LayerNorm32", "from ...modules.norm import LayerNorm32\nimport decoder_memory as _dm\nfrom sparse_partition import decoder_scope as _decoder_scope")
    source = replace_once(source, "        h = self.conv(x)\n        h = h.replace(self.norm(h.feats))\n        h = h.replace(self.mlp(h.feats))\n        return h + x", """        h = self.conv(x)
        if _dm.enabled(self):
            return h.replace(_dm.convnext_residual(h.feats, x.feats, self.norm, self.mlp))
        h = h.replace(self.norm(h.feats))
        h = h.replace(self.mlp(h.feats))
        return h + x""")
    # Fuse row-local normalization and SiLU to avoid a full-size intermediate.
    for attr in ("norm1", "norm2"):
        obj = "x" if attr == "norm1" else "h"
        old = f"        h = {obj}.replace(self.{attr}({obj}.feats))\n        h = h.replace(F.silu(h.feats))"
        new = f"""        if _dm.enabled(self):
            h = {obj}.replace(_dm.chunk_rows({obj}.feats, lambda part: F.silu(self.{attr}(part))))
        else:
            h = {obj}.replace(self.{attr}({obj}.feats))
            h = h.replace(F.silu(h.feats))"""
        if old not in source:
            raise ValueError("Missing residual normalization/activation anchor")
        source = source.replace(old, new)
    # Release the old-scale map after its LAST convolution, not before a
    # convolution that would rebuild it. Keep the new-scale map for later blocks.
    source = replace_once(source, "        h = self.conv1(h)\n        subdiv_binarized = subdiv.replace(subdiv.feats > 0) if subdiv is not None else None", """        h = self.conv1(h)
        if _dm.enabled(self):
            _dm.evict_neighbors(h)
            _dm.release_cache(h)
        subdiv_binarized = subdiv.replace(subdiv.feats > 0) if subdiv is not None else None""")
    source = replace_once(source, "        if self.resample_mode == 'spatial2channel':\n            h = self.conv1(h)\n        h = self._updown(h, subdiv)", """        if self.resample_mode == 'spatial2channel':
            h = self.conv1(h)
        if self.upsample and _dm.enabled(self):
            _dm.evict_neighbors(h)
            _dm.release_cache(h)
        h = self._updown(h, subdiv)""")
    # Nearest-neighbor upsample performs both convolutions at the new scale.
    nearest_start = source.index("class SparseResBlockUpsample3d(nn.Module):")
    nearest_end = source.index("class SparseResBlockS2C3d(nn.Module):")
    nearest = source[nearest_start:nearest_end]
    nearest = replace_once(nearest, "        subdiv_binarized = subdiv.replace(subdiv.feats > 0) if subdiv is not None else None", """        if _dm.enabled(self):
            _dm.evict_neighbors(h)
            _dm.release_cache(h)
        subdiv_binarized = subdiv.replace(subdiv.feats > 0) if subdiv is not None else None""")
    source = source[:nearest_start] + nearest + source[nearest_end:]
    # C2S inference: expand coordinates once and normalize the main branch
    # while streaming. Keep compact skip features until conv2 returns.
    c2s_start = source.index("class SparseResBlockC2S3d(nn.Module):")
    c2s_end = source.index("class SparseConvNeXtBlock3d(nn.Module):")
    c2s = source[c2s_start:c2s_end]
    c2s = replace_once(c2s, "        h = self.updown(h, subdiv_binarized)\\n        x = self.updown(x, subdiv_binarized)", """        if (_dm.enabled(self) and subdiv_binarized is not None
                and h.get_spatial_cache('channel2spatial_2') is None
                and x.get_spatial_cache('channel2spatial_2') is None
                and bool(subdiv_binarized.feats.any().item())):
            h, compact_skip = _dm.expand_c2s_pair(h, x, subdiv_binarized, self.norm2)
            del subdiv_binarized, x
            h = self.conv2(h)
            h = h.replace(_dm.add_compact_skip(h.feats, compact_skip))
            if self.pred_subdiv:
                return h, subdiv
            return h
        h = self.updown(h, subdiv_binarized)
        x = self.updown(x, subdiv_binarized)""")
    source = source[:c2s_start] + c2s + source[c2s_end:]
    # Scope cache eviction and head changes to the decoder; leave encoder forward intact.
    before, decoder = source.split("class SparseUnetVaeDecoder(nn.Module):", 1)
    decoder = replace_once(decoder, """                else:
                    h = block(h)
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.output_layer(h)""", """                else:
                    h = block(h)
        if _dm.enabled(self):
            _dm.evict_neighbors(h, all_scales=True)
            _dm.evict_neighbors(x, all_scales=True)
            for sub in subs:
                _dm.evict_neighbors(sub, all_scales=True)
            _dm.release_cache(h)
            h = h.replace(_dm.decoder_head(h.feats, x.dtype, self.output_layer))
        else:
            h = h.type(x.dtype)
            h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
            h = self.output_layer(h)""")
    # Upsample-only cascade call also leaves maps in the latent's shared cache.
    decoder = replace_once(decoder, "            if i == upsample_times:\n                return h.coords", """            if i == upsample_times:
                if _dm.enabled(self):
                    _dm.evict_neighbors(h, all_scales=True)
                    _dm.evict_neighbors(x, all_scales=True)
                    _dm.release_cache(h)
                return h.coords""")
    for signature in ("    def forward(self, x: sp.SparseTensor, guide_subs:", "    def upsample(self, x: sp.SparseTensor, upsample_times:"):
        decoder = replace_once(decoder, signature, "    @_decoder_scope\\n" + signature)
    return before + "class SparseUnetVaeDecoder(nn.Module):" + decoder

def patch_sparse_conv(source):
    raw = source.encode()
    if hashlib.sha1(f"blob {len(raw)}\\0".encode() + raw).hexdigest() != "d25619475e4bf39307f97d47b3828b19c48cd7da":
        raise ValueError("Unexpected pinned sparse convolution source")
    source = replace_once(source, "from flex_gemm.ops.spconv import sparse_submanifold_conv3d",
                          "from flex_gemm.ops.spconv import sparse_submanifold_conv3d\\nimport sparse_partition as _partition")
    source = replace_once(source, "    neighbor_cache = x.get_spatial_cache(neighbor_cache_key)",
        """    if _partition.should_partition(self, x):
        # Never pass a global neighbor map into the tile path.
        x.get_spatial_cache().pop(neighbor_cache_key, None)
        out = _partition.partitioned_conv(x.feats, x.coords,
            torch.Size([*x.shape, *x.spatial_shape]), self.weight, self.bias,
            self.dilation, sparse_submanifold_conv3d)
        return x.replace(out)
    neighbor_cache = x.get_spatial_cache(neighbor_cache_key)""")
    # No gradients are needed in decoder inference; avoid backward-only map
    # metadata even on the stock path. Training and other models are unchanged.
    return replace_once(source, "        x.feats,\\n        x.coords,\\n        torch.Size([*x.shape, *x.spatial_shape]),\\n        self.weight,\\n        self.bias,",
        """        x.feats.detach() if _partition.inference_active(self) else x.feats,
        x.coords,
        torch.Size([*x.shape, *x.spatial_shape]),
        self.weight.detach() if _partition.inference_active(self) else self.weight,
        self.bias.detach() if self.bias is not None and _partition.inference_active(self) else self.bias,""")

def patch_geometry(source):
    # Apply after existing mesh_workspace lifetime patch.
    old = "    # Extract mesh\n    N = dual_vertices.shape[0]"
    new = """    # Extract mesh
    N = dual_vertices.shape[0]
    if not train and split_weight is not None:
        from geometry_memory import weighted_faces
        mesh_vertices = (coords.float() + dual_vertices) * voxel_size + aabb[0].reshape(1, 3)
        hashmap = _init_hashmap(grid_size, 2 * N, device=coords.device)
        _C.hashmap_insert_3d_idx_as_val_cuda(*hashmap, torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1), *grid_size.tolist())
        faces = weighted_faces(coords, intersected_flag, split_weight,
            flexible_dual_grid_to_mesh.edge_neighbor_voxel_offset,
            flexible_dual_grid_to_mesh.quad_split_1, flexible_dual_grid_to_mesh.quad_split_2,
            hashmap, _C.hashmap_lookup_3d_cuda, grid_size.tolist())
        return mesh_vertices, faces"""
    return replace_once(source, old, new)

def patch_pipeline(source):
    # Apply after existing CuMesh cache patch. Keep exact mesh dtype and values.
    source = replace_once(source, "        meshes, subs = self.decode_shape_slat(shape_slat, resolution)\n        tex_voxels = self.decode_tex_slat(tex_slat, subs)", """        meshes, subs = self.decode_shape_slat(shape_slat, resolution)
        if self.low_vram:
            from decoder_memory import evict_neighbors
            evict_neighbors(shape_slat, all_scales=True)
            evict_neighbors(tex_slat, all_scales=True)
            for sub in subs:
                evict_neighbors(sub, all_scales=True)
            meshes = [mesh.cpu() for mesh in meshes]
            torch.cuda.empty_cache()
        tex_voxels = self.decode_tex_slat(tex_slat, subs)
        if self.low_vram:
            for sub in subs:
                evict_neighbors(sub, all_scales=True)
            evict_neighbors(tex_voxels, all_scales=True)
            del subs
            torch.cuda.empty_cache()
            meshes = [mesh.cuda() for mesh in meshes]""")
    return source

if __name__ == "__main__":
    import sys
    for filename, patch in zip(sys.argv[1:], (patch_decoder, patch_geometry, patch_pipeline, patch_sparse_conv), strict=True):
        path = Path(filename)
        path.write_text(patch(path.read_text(encoding="utf-8")), encoding="utf-8")
