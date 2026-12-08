#pragma once

// One coefficient's exact grafted rational rescale: the folded sprout takes the P correction, the input scalar, the
// grow, each centered /q and the shrink.
#include <cstddef>
#include <cstdint>

#include "math/crt/gl_shadow_crt.cuh"
#include "math/modular/smod.cuh"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"

namespace cuda_gl {

__device__ __forceinline__ void gl_sprout_rational_rescale(
    const GLSproutModDownArgs& args, int comp, size_t idx, int half, uint32_t correction,
    const int32_t (&correction_q)[kGlMaxDrops], int drop_count, int shrink_bits,
    int32_t (&dropped)[kGlMaxDrops], int32_t& shrink, int32_t& centered_sprout) {
    const GLShadowCrtConsts& fc = args.fold;
    // The grow, odd divisions and shrink preserve congruence on the low sprout bits.
    const uint32_t value = args.odd_input ? 0 : gl_shadow_fold_half(args.acc_sh_u[comp], args.acc_sh_v[comp], fc, idx, half);
    uint32_t sprout = (value - correction) * static_cast<uint32_t>(args.inv_p_mod_sprout);

#pragma unroll
    for (int d = 0; d < kGlMaxDrops; ++d) {
        if (d >= drop_count) break;
        const int32_t q = args.d_q[d];
        const uint32_t q_inv = args.d_q_inv[d];
        const int32_t u = __ldcs(args.drop_u[comp][d] + idx);
        const int32_t v = __ldcs(args.drop_v[comp][d] + idx);
        // Centered factors bound each two-product sum below 3 q^2 / 4.
        dropped[d] = cnorm(smred(
            mul_wide_s32(half ? u - v : u + v, half ? args.d_im_factor[d] : args.d_re_factor[d]) -
            mul_wide_s32(correction_q[d], args.d_correction_factor[d]), q, q_inv), q);
    }

#pragma unroll
    for (int d = 0; d < kGlMaxDrops; ++d) {
        if (d >= drop_count) break;
        const int32_t remainder = dropped[d];
#pragma unroll
        for (int t = 0; t < kGlMaxDrops; ++t) {
            if (t <= d || t >= drop_count) continue;
            dropped[t] = smul(dropped[t] - remainder,
                              args.constants->chain_mont[d][args.drop_pos[t] - args.survivor_count],
                              args.d_q[t], args.d_q_inv[t]);
        }
    }

    // Order /P, grow, each /q, then the shrink: unsigned wrapping preserves the low sprout_bits + grow bits through the
    // odd divisions.
    sprout <<= args.grow_bits;
#pragma unroll
    for (int d = 0; d < kGlMaxDrops; ++d) {
        if (d >= drop_count) break;
        sprout = (sprout - static_cast<uint32_t>(dropped[d])) * static_cast<uint32_t>(args.constants->inv_q_mod_sprout[d]);
    }

    shrink = 0;
    if (shrink_bits != 0) {
        const uint32_t modulus = uint32_t{1} << shrink_bits;
        const uint32_t low = sprout & (modulus - 1);
        const bool round = low > (modulus >> 1);
        // Positive half-way remainders are kept, including a complete shrink.
        shrink = static_cast<int32_t>(low - (round ? modulus : 0));
        sprout = (sprout >> shrink_bits) + round;
    }
    if (args.direct_sh_u[comp][0] != nullptr)
        sprout += gl_shadow_fold_half(args.direct_sh_u[comp], args.direct_sh_v[comp], fc, idx, half);
    const uint32_t mask = static_cast<uint32_t>(args.mask_new >> shrink_bits);
    centered_sprout = gl_shadow_center_pow2(static_cast<int64_t>(sprout & mask), mask);
}

}  // namespace cuda_gl
