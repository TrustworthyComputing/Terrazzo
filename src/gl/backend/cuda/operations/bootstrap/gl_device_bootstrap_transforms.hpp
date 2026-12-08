#pragma once

#include <cmath>
#include <stdexcept>
#include "operations/core/gl_device_api.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "operations/core/gl_device_operation_internal.hpp"
#include "runtime/gl_device_require.hpp"

namespace cuda_gl {

struct GLCtSXOperator {
    GLDeviceBuffer weights;
    uint64_t divisor = 0, max_lift = 0;
};

struct GLSliceXPlan {
    std::shared_ptr<GLKeyswitchData> driver;
    GLDeviceBuffer weights;
    std::vector<int32_t> direct;
    long double scale = 1;
};

struct GLBootstrapTransform {
    size_t level = 0, drop_count = 1, y_extent = 0;
    long double w_scale = 1;
    std::unique_ptr<GLWScalarDiagonals> w_scalar_diagonals;
    GLResidueOperand x_op;
    GLCtSXOperator cts_x;
    std::unique_ptr<GLSliceXPlan> slice_x;
    std::unique_ptr<GLWScalarDiagonals> slice_w;
};

inline void gl_device_bootstrap_w_scale(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
    long double scale, size_t drops = 0) {
    ct.scale *= scale;
    if (ct.exact_scale.configured) {
        const int64_t bits = std::llround(std::log2(static_cast<double>(scale)));
        gl_device_require(std::exp2(static_cast<double>(bits)) == static_cast<double>(scale),
            "exact-scale bootstrap requires a power-of-two W plaintext scale");
        ct.exact_scale.multiply_pow2(bits);
    }
    gl_device_drop_metadata(ctx, ct, drops);
}

std::unique_ptr<GLSliceXPlan> gl_device_make_slice_x(
    GLDeviceContext& ctx, bool cts, size_t level, long double scale, long double factor);
void gl_device_slice_x_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLSliceXPlan& plan, bool cts);
void gl_device_modraise_slice(GLDeviceContext& ctx, GLDeviceCiphertext& out, GLDeviceCiphertext& ct, const GLSliceXPlan& plan);

GLCtSXOperator gl_device_make_cts_x_operator(
    GLDeviceContext& ctx, size_t level, long double transform_scale);
void gl_device_modraise_ctsx_consume(GLDeviceContext& ctx, GLDeviceCiphertext& out,
    GLDeviceCiphertext& ct, size_t level, const GLCtSXOperator& op);

}  // namespace cuda_gl
