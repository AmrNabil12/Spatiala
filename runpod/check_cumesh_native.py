"""Compile regressions against actual CuMesh source, without importing PyTorch.

Docker runs the host check and compiles the CUDA checks. Run without --host-only
on a CUDA machine to execute the lookup and CUB reduction checks as well.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


HARNESS = r'''
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <cstring>
#include <new>
#include "dtypes.cuh"
#include "hash/hash.cuh"

// The function below is copied from the specified source revision, not reimplemented.
{lookup}

#define CHECK(call) do {{ cudaError_t e = (call); if (e != cudaSuccess) {{ \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 2; }} }} while (0)

template<typename K>
__global__ void lookup_test(float* output) {{
    __shared__ K keys[8];
    __shared__ uint32_t vals[8];
    float distances[1] = {{-.125f}};
    for (int i = 0; i < 8; ++i) {{ keys[i] = std::numeric_limits<K>::max(); vals[i] = 0; }}
    linear_probing_insert(keys, vals, K(21), uint32_t(0), size_t(8));
    output[0] = get_vertex_val(keys, vals, distances, 8, 1, 1, 1, 4, 4, 4);
    output[1] = get_vertex_val(keys, vals, distances, 8, 2, 1, 1, 4, 4, 4);
}}

__global__ void initialize(cumesh::Vec3f* values) {{
    for (int i = 0; i < 6; ++i) values[i] = cumesh::Vec3f(1.f, 2.f, 3.f);
}}

int main(int argc, char** argv) {{
    // A user-provided device-only ctor must not leave CUB's host identity
    // dependent on the bytes previously occupying its stack storage.
    alignas(cumesh::Vec3f) unsigned char storage[sizeof(cumesh::Vec3f)];
    std::memset(storage, 0x3f, sizeof(storage));
    auto identity = new (storage) cumesh::Vec3f{{}};
    if (identity->x != 0 || identity->y != 0 || identity->z != 0) {{
        std::fprintf(stderr, "FAIL: reduction identity was not zero initialized\n");
        return 1;
    }}
    std::puts("PASS: poisoned host reduction identity is zero");
    if (argc > 1 && std::strcmp(argv[1], "--host-only") == 0) return 0;

    float *output;
    CHECK(cudaMalloc(&output, 2 * sizeof(float)));
    float host[2];
    lookup_test<uint32_t><<<1, 1>>>(output);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(host, output, sizeof(host), cudaMemcpyDeviceToHost));
    if (host[0] != -.125f || host[1] != 1e6f) return 3;
    lookup_test<uint64_t><<<1, 1>>>(output);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(host, output, sizeof(host), cudaMemcpyDeviceToHost));
    if (host[0] != -.125f || host[1] != 1e6f) return 4;
    CHECK(cudaFree(output));
    std::puts("PASS: 32/64-bit sparse lookups preserve hits and safely handle misses");

    cumesh::Vec3f *input, *result;
    int *offsets;
    CHECK(cudaMalloc(&input, 6 * sizeof(cumesh::Vec3f)));
    CHECK(cudaMalloc(&result, 2 * sizeof(cumesh::Vec3f)));
    CHECK(cudaMalloc(&offsets, 3 * sizeof(int)));
    int host_offsets[3] = {{0, 3, 6}};
    CHECK(cudaMemcpy(offsets, host_offsets, sizeof(host_offsets), cudaMemcpyHostToDevice));
    initialize<<<1, 1>>>(input);
    CHECK(cudaGetLastError());
    size_t size = 0;
    CHECK(cub::DeviceSegmentedReduce::Sum(nullptr, size, input, result, 2, offsets, offsets + 1));
    void *scratch;
    CHECK(cudaMalloc(&scratch, size));
    for (int repeat = 0; repeat < 5; ++repeat) {{
        CHECK(cudaMemset(result, 0x3f, 2 * sizeof(cumesh::Vec3f)));
        CHECK(cub::DeviceSegmentedReduce::Sum(scratch, size, input, result, 2, offsets, offsets + 1));
        cumesh::Vec3f sums[2];
        CHECK(cudaMemcpy(sums, result, sizeof(sums), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 2; ++i) if (sums[i].x != 3.f || sums[i].y != 6.f || sums[i].z != 9.f) return 5;
    }}
    CHECK(cudaFree(scratch)); CHECK(cudaFree(offsets)); CHECK(cudaFree(result)); CHECK(cudaFree(input));
    std::puts("PASS: repeated CUB hole-center reductions equal their analytic sums");
    return 0;
}}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--host-only', action='store_true')
    parser.add_argument('--nvcc-flag', action='append', default=[])
    args = parser.parse_args()
    native = args.source.resolve() / 'src'
    source = (native / 'remesh/simple_dual_contour.cu').read_text(encoding='utf-8')
    start = source.index('template<typename T>')
    end = source.index('\ntemplate<typename T>', start + 1)
    nvcc = shutil.which('nvcc')
    if nvcc is None:
        parser.error('nvcc is required to compile the actual native regression checks')
    with tempfile.TemporaryDirectory(prefix='spatiala-native-check-') as directory:
        work = Path(directory)
        program = work / 'check.cu'
        program.write_text(HARNESS.format(lookup=source[start:end]), encoding='utf-8')
        binary = work / ('check.exe' if os.name == 'nt' else 'check')
        subprocess.run([nvcc, '-std=c++17', '--expt-relaxed-constexpr', '-arch=sm_86', '-I', str(native), *args.nvcc_flag,
                        str(program), '-o', str(binary)], cwd=work, check=True)
        subprocess.run([str(binary), *(['--host-only'] if args.host_only else [])], check=True)


if __name__ == '__main__':
    main()
