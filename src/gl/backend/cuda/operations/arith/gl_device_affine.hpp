#pragma once

#include <optional>
#include <span>
#include "operations/arith/gl_device_product.hpp"

namespace cuda_gl {

void gl_device_prepare_square_rescale(GLDeviceContext& ctx, GLDeviceCiphertext& ct, long double logical_scale);

void gl_device_drop_to_level_inplace(GLDeviceCiphertext& ct, size_t level);
void gl_device_align_sprout_bits_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, uint8_t sprout_bits);
void gl_device_align_operand_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
    size_t level, uint8_t sprout_bits);
const GLDeviceCiphertext& gl_device_aligned_operand(GLDeviceContext& ctx,
    const GLDeviceCiphertext& src, size_t level, uint8_t sprout_bits,
    std::optional<GLDeviceCiphertext>& owned);
GLDeviceCiphertext gl_device_align_affine_input(GLDeviceContext& ctx, GLDeviceCiphertext ct,
    size_t level, long double scale, size_t components, uint8_t sprout_bits);
void gl_device_add_aligned(GLDeviceContext& ctx, GLDeviceCiphertext& dst, const GLDeviceCiphertext& src);

struct GLAffineTerms {
    std::span<const GLDeviceCiphertext* const> sources;
    std::span<const double> scalars;
    double constant = 0.0;
};
inline constexpr size_t kGlDeviceAffineChunkTerms = 3;

std::optional<GLDeviceCiphertext> gl_device_try_linear_combination(
    GLDeviceContext& ctx, const GLAffineTerms& terms, size_t level,
    long double initial_scale, long double coefficient_scale,
    uint8_t sprout_bits = 0, const GLRescaleStep* rescale = nullptr);
bool gl_device_try_tensor_affine_inplace(
    GLDeviceContext& ctx, GLDeviceCiphertext& lhs, const GLDeviceCiphertext& rhs,
    const GLAffineTerms& terms, size_t level, long double coefficient_scale);

GLDeviceCiphertext gl_device_zero_like(GLDeviceContext& ctx, const GLDeviceCiphertext& ref,
    size_t level, long double scale, uint8_t sprout_bits = 0);

// Each split half times +-sqrt(-1) mod its limb (exact, no level).
void gl_device_mul_i_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct);

}  // namespace cuda_gl
