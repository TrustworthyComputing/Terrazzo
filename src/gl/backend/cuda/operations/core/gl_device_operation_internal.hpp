#pragma once

#include <algorithm>
#include <cmath>
#include <bit>
#include <utility>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include "math/ntt/ntt_tables.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include "operations/core/gl_device_ciphertext_shape.hpp"
#include "runtime/gl_device_require.hpp"

namespace cuda_gl {

struct GLRationalRescale {
    size_t drops;
    size_t grow;
    size_t shrink;

    GLRationalRescale(const GLDeviceContext& ctx, const GLDeviceCiphertext& ct,
               size_t drop_count, int64_t shift)
        : GLRationalRescale(ctx, ct, drop_count,
                     shift < 0 ? static_cast<uint64_t>(-(shift + 1)) + 1 : 0,
                     shift > 0 ? static_cast<uint64_t>(shift) : 0) {}

    GLRationalRescale(const GLDeviceContext& ctx, const GLDeviceCiphertext& ct,
               size_t drop_count, size_t grow_bits, size_t shrink_bits)
        : drops(drop_count), grow(grow_bits), shrink(shrink_bits) {
        gl_device_require(ct.level <= ctx.max_level(),
            "rational rescale level above context");
        gl_device_require(drops <= ct.level,
            "rational rescale drops every Q limb");
        const size_t limit = ctx.params().getSproutConfig().top_sprout_bits;
        gl_device_require(ct.sprout_bits <= limit && grow <= limit - ct.sprout_bits,
            "rational rescale exceeds top_sprout_bits");
        gl_device_require(shrink <= ct.sprout_bits + grow,
            "rational rescale shrinks beyond the live sprout");
    }
};

inline bool gl_device_storage_ok(const GLDeviceContext& ctx, const GLDeviceCiphertext& ct, size_t comps = 2) {
    if (ct.level > ctx.max_level() || ct.comp_count() == 0 || (comps && ct.comp_count() != comps) ||
        ct.side_limb_count != 0 || std::find(ct.comps.begin(), ct.comps.end(), nullptr) != ct.comps.end() ||
        (ct.sprout_bits == 0) != (ct.sprout_limb_count == 0)) return false;
    const size_t extent = ct.comps[0]->y_extent();
    if (extent == 0 || extent > ctx.n() || (extent & (extent - 1)) != 0)
        return false;
    for (const auto& poly : ct.comps) {
        if (poly->n() != ctx.n() || poly->phi() != ctx.phi() ||
            poly->y_extent() != extent || poly->limb_count() < ct.limb_count() ||
            ct.shadow_slots > poly->limb_count() - ct.limb_count()) return false;
    }
    return ct.sprout_bits == 0 || (ct.sprout_bits <= ctx.params().getSproutConfig().top_sprout_bits &&
        ct.sprout_limb_count == ctx.shadow_count() && ct.shadow_slots >= ct.sprout_limb_count);
}

inline GLRationalRescale gl_device_validate_rescale(GLDeviceContext& ctx, const GLDeviceCiphertext& ct,
                                  size_t drops, int64_t shift,
                                  uint64_t scalar_a = 1, uint64_t scalar_b = 1) {
    const GLRationalRescale rational(ctx, ct, drops, shift);
    gl_device_require(gl_device_storage_ok(ctx, ct, 0), "graft rescale has malformed ciphertext storage");
    const bool active = ct.sprout_bits != 0;
    gl_device_require(scalar_a > 0 && scalar_b > 0,
        "graft rescale has a zero scalar");
    const bool plain = !active && shift == 0;
    gl_device_require((scalar_a == 1 && scalar_b == 1) || active || rational.grow > 0 || plain,
        "graft prescale requires an active or grown sprout");
    if (plain) return rational;
    double bits = ct.active_sprout_segment_bits();
    // Fused rescale reconstructs the input shadows before the scalars and grow, so only the input lift must fit the
    // shadow CRT.
    if (!(active && drops > 0 && drops <= kGlDeviceMaxDrops)) {
        bits += rational.grow;
        if (scalar_a != 1) bits += std::bit_width(scalar_a);
        if (scalar_b != 1) bits += std::bit_width(scalar_b);
    }
    gl_device_require_sprout_capacity(ctx, bits, "graft rescale input");
    return rational;
}

inline void gl_device_grow_sprout_metadata(GLDeviceCiphertext& ct, size_t bits) {
    ct.sprout_bits = static_cast<uint8_t>(ct.sprout_bits + bits);
    ct.scale *= std::exp2(static_cast<long double>(bits));
    if (ct.exact_scale.configured) ct.exact_scale.multiply_pow2(bits);
}

inline void gl_device_drop_metadata(GLDeviceContext& ctx, GLDeviceCiphertext& ct, size_t drops) {
    for (size_t d = 0; d < drops; ++d) {
        const uint64_t q = ctx.tables().modulus(ct.level);
        ct.scale /= static_cast<long double>(q);
        if (ct.exact_scale.configured) ct.exact_scale.divide_prime(q);
        --ct.level;
    }
}

inline void gl_device_shrink_sprout_metadata(GLDeviceCiphertext& ct, size_t bits) {
    ct.sprout_bits = static_cast<uint8_t>(ct.sprout_bits - bits);
    ct.scale /= std::exp2(static_cast<long double>(bits));
    if (ct.exact_scale.configured) ct.exact_scale.multiply_pow2(-static_cast<int64_t>(bits));
    if (ct.sprout_bits == 0) {
        ct.sprout_limb_count = 0;
        gl_device_release_detached_sprout_storage(ct);
    }
}

inline void gl_device_commit_rational_rescale(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
                              const GLRationalRescale& rational) {
    if (rational.grow) gl_device_grow_sprout_metadata(ct, rational.grow);
    gl_device_drop_metadata(ctx, ct, rational.drops);
    if (rational.shrink) gl_device_shrink_sprout_metadata(ct, rational.shrink);
    ct.mark_sprout_folded();
}

}  // namespace cuda_gl
