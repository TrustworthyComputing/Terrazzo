#pragma once

#include "operations/arith/gl_device_scalar_internal.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/core/gl_device_operation_internal.hpp"

namespace cuda_gl {

// Alpha, not the context's material-generation flag, determines the live arithmetic basis.
inline void gl_device_check_product_input(const GLDeviceContext& ctx, const GLDeviceCiphertext& ct) {
    gl_device_require(gl_device_storage_ok(ctx, ct) && ct.comps[0]->y_extent() == ctx.n() &&
        std::isfinite(ct.scale) && ct.scale > 0, "product: invalid full-plane operand");
}

inline GLCiphertextMetadata gl_device_product_metadata(GLDeviceContext& ctx,
                                       const GLDeviceCiphertext& src,
                                       long double weight_scale,
                                       double segment_bits = -1,
                                       GLDeviceCiphertext* mutable_src = nullptr,
                                       double weight_bits = -1, bool eval_xw = false) {
    gl_device_require(std::isfinite(weight_scale) && weight_scale > 0 &&
                std::isfinite(src.scale * weight_scale) && src.scale * weight_scale > 0,
            "product: invalid scale");
    GLCiphertextMetadata result = src;
    result.scale *= weight_scale;
    if (result.exact_scale.configured) {
        int exponent;
        if (std::frexp(weight_scale, &exponent) == 0.5L)
            result.exact_scale.multiply_pow2(exponent - 1);
        else
            result.exact_scale = {};
    }
    if (mutable_src && src.sprout_bits && segment_bits < 0)
        segment_bits = gl_device_prepare_sprout(ctx, *mutable_src, [&](double bits) {
            return gl_device_sprout_product_segment_bits(ctx, bits, weight_bits >= 0 ? weight_bits
                : static_cast<double>(ctx.params().getSproutConfig().top_sprout_bits), eval_xw);
        }, "plaintext product");
    else {
        if (segment_bits < 0)
            segment_bits = src.sprout_bits ? gl_device_sprout_product_segment_bits(ctx, src.active_sprout_segment_bits(),
                static_cast<double>(ctx.params().getSproutConfig().top_sprout_bits)) : 0;
        gl_device_require_sprout_capacity(ctx, segment_bits, "plaintext product");
    }
    result.sprout_segment_bits = segment_bits;
    return result;
}
}  // namespace cuda_gl
