#pragma once
#include <algorithm>
#include <cstdlib>
#include <initializer_list>
#include <span>
#include <vector>

// Graft sprout management: each operation brings its operands' sprouts into the state it needs, so callers never handle
// sprouts.

#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"

namespace cuda_gl {

double gl_device_sprout_capacity_bits(const GLDeviceContext& ctx);
// Per Y slice (EvalXW, 4 n p terms) or the ring product over Y (n times as many).
double gl_device_sprout_product_segment_bits(
    const GLDeviceContext& ctx, double lhs_bits, double rhs_bits, bool y_slices = false);
double gl_device_sprout_sum_segment_bits(double lhs_bits, double rhs_bits);
bool gl_device_sprout_fits(const GLDeviceContext& ctx, double required_bits);
void gl_device_require_sprout_capacity(
    const GLDeviceContext& ctx, double required_bits, const char* operation);

void gl_device_release_detached_sprout_storage(GLDeviceCiphertext& ct);
void gl_device_ensure_sprout_storage(GLDeviceContext& ctx, GLDeviceCiphertext& ct);
void gl_device_canonicalize_sprout_eval_xw_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct);
void gl_device_canonicalize_sprout_eval_xw_inplace(GLDeviceContext& ctx, std::span<GLDeviceCiphertext* const> cts);
void gl_device_compact_to_active_storage(GLDeviceCiphertext& ct);

// Only a mutable operand may be folded; recovery is proven to fit before touching it.
template <class Bound>
double gl_device_prepare_sprout(GLDeviceContext& ctx, GLDeviceCiphertext& ct, Bound bound, const char* operation) {
    double bits = bound(ct.active_sprout_segment_bits());
    if (!gl_device_sprout_fits(ctx, bits)) {
        bits = bound(ct.sprout_bits);
        gl_device_require_sprout_capacity(ctx, bits, operation);
        gl_device_canonicalize_sprout_eval_xw_inplace(ctx, ct);
    }
    return bits;
}

}  // namespace cuda_gl
