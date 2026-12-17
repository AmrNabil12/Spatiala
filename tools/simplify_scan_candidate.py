"""P29 source-level CuMesh compaction candidate.
No edge-collapse decision, scan operation or compaction kernel changes.
GPU compilation and native runtime validation still required."""
import hashlib
from pathlib import Path

def patch(src):
    anchor="static __global__ void compress_vertices_kernel("
    assert src.count(anchor)==1
    src=src.replace(anchor,"""static __global__ void p29_fill_one(int* dst, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = 1;
}

"""+anchor,1)
    anchor="    ctx.vertices_map.fill(1);\n    ctx.faces_map.fill(1);"
    assert src.count(anchor)==1
    src=src.replace(anchor,"""    // Identical integer values; do not stage huge host vectors or synchronize.
    p29_fill_one<<<(V+1+BLOCK_SIZE-1)/BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(ctx.vertices_map.ptr,V+1);
    CUDA_CHECK(cudaGetLastError());
    p29_fill_one<<<(F+1+BLOCK_SIZE-1)/BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(ctx.faces_map.ptr,F+1);
    CUDA_CHECK(cudaGetLastError());""",1)
    start=src.index("    // update vertices buffer\n",src.index("void collapse_edges("))
    end=src.index("    // compress faces\n",start)
    stock=src[start:end]
    assert stock.count("cub::DeviceScan::ExclusiveSum")==4 and stock.count("cudaStreamSynchronize")==2
    # Query both scratch sizes before executing either scan; one allocation
    # and ordered use on the same stream. Preserve both input/output pointers.
    new="""    size_t vertex_scan_bytes=0, face_scan_bytes=0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, vertex_scan_bytes, ctx.vertices_map.ptr, V+1, stream));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, face_scan_bytes, ctx.faces_map.ptr, F+1, stream));
    ctx.cub_temp_storage.resize(vertex_scan_bytes > face_scan_bytes ? vertex_scan_bytes : face_scan_bytes);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        ctx.cub_temp_storage.ptr, vertex_scan_bytes, ctx.vertices_map.ptr, V+1, stream));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        ctx.cub_temp_storage.ptr, face_scan_bytes, ctx.faces_map.ptr, F+1, stream));
    int new_num_vertices, new_num_faces;
    CUDA_CHECK(cudaMemcpyAsync(&new_num_vertices, ctx.vertices_map.ptr + V, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&new_num_faces, ctx.faces_map.ptr + F, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // compress vertices
    ctx.temp_storage.resize(new_num_vertices * sizeof(float3));
    compress_vertices_kernel<<<(V+BLOCK_SIZE-1)/BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        ctx.vertices_map.ptr,
        ctx.vertices.ptr,
        V,
        reinterpret_cast<float3*>(ctx.temp_storage.ptr)
    );
    CUDA_CHECK(cudaGetLastError());
    swap_buffers(ctx.temp_storage, ctx.vertices);

"""
    return src[:start]+new+src[end:]
