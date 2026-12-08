#pragma once

#include <cstddef>
#include <span>
#include "runtime/gl_device_memory.hpp"
#include "gl/parameters/gl_device_parameter_generation.hpp"
#include <vector>
#include <cstdint>
#include <optional>

namespace cuda_gl {
class GLDeviceContext;
struct GLDeviceCiphertext;
struct GLDevicePlaintext;
struct GLResidueOperand;

inline constexpr uint32_t kMaxOperandBlocks = 16;

// A PCMM operand in IFFT form, rounded times coefficient_multiplier per limb; per_w: phi FP64 n x n matrices.
struct GLIfftOperandView {
    const void* packed = nullptr;
    std::size_t n = 0;
    double plaintext_scale = 0.0;
    bool fp32 = false;
    bool coefficient_basis = false;
    double coefficient_multiplier = 1.0;
    bool per_w = false;
    // payload sum_b selectors[b][w] packed[b][k][c]
    const void* selectors = nullptr;
    uint32_t blocks = 0;
};

// factor * lhs * rhs - addend_scale_ratio * addend + constant, all joined before the relinearization tail.
struct GLProductAffine {
    uint64_t factor = 1;
    const GLDeviceCiphertext* addend = nullptr;
    double constant = 0.0;
    uint64_t addend_scale_ratio = 1;
};

// out = Rescale(Relin(product)); out may be lhs, lhs == rhs squares, rhs may be a K = 1 slice.
// Out of place, out's level and sprout_bits name the boundary; wider operands are read, narrower ones grown.
void gl_device_product(GLDeviceContext& ctx, GLDeviceCiphertext& out, const GLDeviceCiphertext& lhs,
    const GLDeviceCiphertext& rhs, const GLRescaleStep& step, const GLProductAffine& affine = {});

void gl_device_pmult_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
    const GLDevicePlaintext& pt);

// The PCMM output (or accumulator) is EvalXW.
void gl_device_matmul(GLDeviceContext& ctx, GLDeviceCiphertext& dst,
    const GLDeviceCiphertext& src, const GLIfftOperandView& weight);
struct GLColumnSlab {
    GLDeviceBuffer data;
    size_t count = 0, limbs = 0, level = 0, sprout_bits = 0;
    long double scale = 0.0L;
};
GLColumnSlab gl_device_encode_columns(GLDeviceContext& ctx, const void* u, const void* tx, const void* mwt, size_t count,
                                      size_t columns, size_t level, long double scale);
GLDeviceCiphertext gl_device_columns_dot(GLDeviceContext& ctx, std::span<const GLDeviceCiphertext* const> srcs,
                                         const GLColumnSlab& slab, const GLRescaleStep& step);
long double gl_device_pcmm_operand_scale(const GLIfftOperandView& op);
void gl_device_matmul_accumulate(GLDeviceContext& ctx, GLDeviceCiphertext& dst,
    const GLDeviceCiphertext& src, const GLIfftOperandView& weight, bool subtract);

// CCMM relinearizes K1 + K2 through one shared ModDown into an EvalXW output aliasing neither input; consume
// (distinct inputs) frees both inputs' planes.
void gl_device_ctct_matmul(GLDeviceContext& ctx, GLDeviceCiphertext& out, GLDeviceCiphertext& lhs,
                           GLDeviceCiphertext& rhs, bool consume);

}  // namespace cuda_gl
