"""Last-use native workspace release. No changes to kernels or arithmetic."""
import hashlib
from pathlib import Path

SOURCE_BLOB = "0f6e3a8c3fb9c92d2a57c32afe5b03e0c264d256"
HEADER = "#include <cuda_runtime.h>\n"
HEADER_NEW = HEADER + "#include <cstdlib>\n#include <c10/cuda/CUDAStream.h>\n"
ANCHOR = """    auto total_valid_signal = prefix_sum_neighbor_mask[-1].item<int32_t>();
    auto valid_signal_i = torch::empty({total_valid_signal}, torch::dtype(torch::kUInt32).device(neighbor_map.device()));
"""
REPLACEMENT = """    auto total_valid_signal = prefix_sum_neighbor_mask[-1].item<int32_t>();
    // The existing scalar item() has synchronized this default-stream prefix
    // sum. Neither binary_code nor neigh_mask_T has any subsequent reader.
    // Keep the original argsort, cumsum, gather and all five outputs.
    const char* memory_only = std::getenv("SPATIALA_MEMORY_ONLY");
    if (memory_only && memory_only[0] == '1' && memory_only[1] == '\\0' &&
        c10::cuda::getCurrentCUDAStream(neighbor_map.get_device()).stream() == nullptr) {
        binary_code = torch::Tensor();
        neigh_mask_T = torch::Tensor();
    }
    auto valid_signal_i = torch::empty({total_valid_signal}, torch::dtype(torch::kUInt32).device(neighbor_map.device()));
"""


def patched_source(source):
    if source.count(HEADER) != 1 or source.count(ANCHOR) != 1:
        raise ValueError("Unexpected FlexGEMM native source")
    return source.replace(HEADER, HEADER_NEW, 1).replace(ANCHOR, REPLACEMENT, 1)


def apply(path):
    raw = path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + bytes([0]) + raw).hexdigest()
    if blob != SOURCE_BLOB:
        raise ValueError("Unexpected FlexGEMM source blob: " + blob)
    path.write_text(patched_source(raw.decode("utf-8")))


if __name__ == "__main__":
    import sys
    apply(Path(sys.argv[1]))
