#pragma once

#include <span>
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_operand_views.hpp"

namespace cuda_gl {

enum class GLKeyswitchKind { Relin, Sigma, ConjugateTranspose, Matmul };
struct GLKeyswitchKeySpec {
    GLKeyswitchKind kind = GLKeyswitchKind::Relin;
    GLDeviceContext::SigmaOp op = GLDeviceContext::SigmaOp::Conjugate;
    int64_t step = 0;
};

struct GLKeyswitchInput {
    GLMutablePlanePairs units, shadows;
    GLKeyswitchKeySpec key;
    double source_segment_bits = -1.0;
};

GLKeyswitchInput gl_device_keyswitch_input(const GLDeviceCiphertext& shape, GLDevicePoly3D& poly, GLKeyswitchKeySpec key = {});
GLKeyswitchInput gl_device_keyswitch_input(GLMutablePlanePairs planes, size_t units, GLKeyswitchKeySpec key = {});
// A small key switches a full plane in tiles of K Y slices (K (Q + P + sprout) <= n, at most 8); big keys switch it
// whole.
size_t gl_device_keyswitch_tile(const GLDeviceContext& ctx, size_t level, size_t sprout_bits);
size_t gl_device_prepare_keyswitch(GLDeviceContext& ctx, size_t level, size_t sprout_bits,
               size_t extent, GLKeyswitchKeySpec key = {});
GLMutablePlanePairs gl_device_keyswitch_staging(
    GLDeviceContext& ctx, const GLDeviceCiphertext& ct);

size_t gl_device_prepare_grafted_galois(GLDeviceContext& ctx, size_t level, size_t bits, bool pair);
void gl_device_grafted_galois(GLDeviceContext& ctx, size_t level, size_t bits,
    std::span<const GLKeyswitchInput> terms, const GLKeyswitchComponent& b,
    const GLKeyswitchComponent& a, bool add_a);

// A step rescales the output: fused into the ModDown when the keyswitch allows, else by the one rescale.
void gl_device_run_keyswitch(GLDeviceContext& ctx, GLDeviceCiphertext& out, std::span<const GLKeyswitchInput> terms,
         const GLRescaleStep* step = nullptr, bool add_a = true, GLDevicePoly3D* b = nullptr,
         const GLModDownOutput* output_store = nullptr);

}  // namespace cuda_gl
