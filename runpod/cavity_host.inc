// Included only in the diagnostic CuMesh binding. Source buffers are borrowed.
// Return one bounded contiguous CPU block, never a device tensor or raw pointer.
.def("spatiala_host_rows", [](const cumesh::CuMesh& mesh, bool faces,
                              int64_t start, int64_t rows) {
    const int64_t size = faces ? mesh.faces.size : mesh.vertices.size;
    TORCH_CHECK(start >= 0 && rows > 0 && rows <= 262144 && start <= size - rows,
                "Invalid diagnostic mesh slice");
    const void* source = faces ? static_cast<const void*>(mesh.faces.ptr + start)
                               : static_cast<const void*>(mesh.vertices.ptr + start);
    const auto dtype = faces ? torch::kInt32 : torch::kFloat32;
    auto result = torch::empty({rows, 3}, torch::dtype(dtype).device(torch::kCPU));
    const size_t stride = faces ? sizeof(int3) : sizeof(float3);
    const auto status = cudaMemcpy2D(result.data_ptr(), 12, source, stride, 12, rows,
                                     cudaMemcpyDeviceToHost);
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
    return result;
})
