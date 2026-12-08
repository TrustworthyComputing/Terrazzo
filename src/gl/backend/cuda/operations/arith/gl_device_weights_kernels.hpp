#pragma once
// Plaintext weight operands built on the device from binary16 matrices.

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

namespace cuda_gl {

// Each value times scale[a] and signs[a mod width], then an exact Walsh-Hadamard transform per run of width.
void launch_rotate_axis(const void* src, bool half, float* dst, uint32_t rows, uint32_t cols, bool along_rows,
                        uint32_t width, const float* scale, const float* signs, float norm);

struct GLWeightView {
    const float* m = nullptr;
    uint32_t stride = 0;
    const int32_t* in = nullptr;
    const int32_t* out = nullptr;
    uint32_t in_count = 0, out_count = 0;
    bool transposed = false;
    double scale = 1.0;
};

void launch_slice_columns(const GLWeightView& w, void* u, uint32_t blocks, uint32_t babies, uint32_t in_slices,
                          uint32_t out_slices, bool real_inputs);

// A permutation times a diagonal: entry i reads index perm[i] times factor[i]; null perm: identity.
struct GLMonomial {
    const int32_t* perm = nullptr;
    const double* factor = nullptr;
};

void launch_blocked_operand(const GLWeightView& w, void* p, void* q, bool wide, uint32_t blocks, uint32_t babies,
                            uint32_t k, uint32_t j, uint32_t g, uint32_t a, bool real_inputs, GLMonomial rows,
                            GLMonomial cols);

void launch_complex_products(const void* left, size_t left_stride, const void* right, size_t right_stride, void* out,
                             uint32_t count);

}  // namespace cuda_gl
