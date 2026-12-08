#ifndef CUDA_GL_SHADOW_CRT_CUH
#define CUDA_GL_SHADOW_CRT_CUH
#include "math/crt/gl_shadow_crt_consts.hpp"
#include "math/modular/smod.cuh"
namespace cuda_gl {
static_assert(kGlSproutCapacityGuardBits >= 0.01L);  // rounding margin exceeds the FP32 error
// |x/S| <= 2^-1.28 keeps sum(c_j/q_j) 0.088 from a half integer, so four FP32 terms round the quotient exactly.
template <class Constants>
__device__ __forceinline__ uint32_t gl_shadow_fold_half(
    const int32_t* const* sh_u, const int32_t* const* sh_v, const Constants& fc, size_t idx, int half) {
    if (fc.shadow_count == 0) return 0;
    const int row = fc.shadow_count - 1;
    uint32_t low = 0;
    float quotient = 0;
#pragma unroll
    for (int j = 0; j < kGlMaxShadows; ++j) if (j < fc.shadow_count) {
        const int32_t u = __ldcs(sh_u[j] + idx), v = __ldcs(sh_v[j] + idx);
        const int32_t digit = smul(half ? u - v : u + v,
            half ? fc.inv_two_i_hat[row][j] : fc.inv_two_hat[row][j], fc.q[j], fc.q_inv[j]);
        if (fc.shadow_count == 1) return static_cast<uint32_t>(digit);
        low += static_cast<uint32_t>(digit) * fc.hat_low[row][j];
        quotient = __fmaf_rn(static_cast<float>(digit), fc.reciprocal[j], quotient);
    }
    return low - static_cast<uint32_t>(__float2int_rn(quotient)) * fc.product_low[row];
}

__device__ __forceinline__ int32_t gl_shadow_center_pow2(int64_t v, uint32_t mask) {
    const uint32_t low = static_cast<uint32_t>(v) & mask;
    const uint32_t sign = (mask >> 1) + 1;
    return static_cast<int32_t>(low - ((low & sign) != 0 ? mask + 1 : 0));
}

template <bool Centered = true>
__device__ __forceinline__ int2 gl_shadow_reduce_pair(uint2 value, uint32_t mask) {
    if constexpr (Centered) {
        return make_int2(
            static_cast<int32_t>(gl_shadow_center_pow2(
                static_cast<int64_t>(value.x & mask), mask)),
            static_cast<int32_t>(gl_shadow_center_pow2(
                static_cast<int64_t>(value.y & mask), mask)));
    } else {
        return make_int2(static_cast<int32_t>(value.x & mask),
                         static_cast<int32_t>(value.y & mask));
    }
}

// Canonical scaled residues: one integer sum feeds ordinary targets and the sprout without a CRT correction.
__device__ __forceinline__ void gl_shadow_crt_add_pair(
    uint2& sum, int32_t re, int32_t im, uint32_t cofactor) {
    sum.x += static_cast<uint32_t>(re) * cofactor;
    sum.y += static_cast<uint32_t>(im) * cofactor;
}

template <bool Centered = true>
__device__ __forceinline__ int2 gl_shadow_scale_pair(
    int2 value, uint32_t scalar, uint32_t mask) {
    return gl_shadow_reduce_pair<Centered>(make_uint2(
        static_cast<uint32_t>(value.x) * scalar,
        static_cast<uint32_t>(value.y) * scalar), mask);
}

template <class Constants>
__device__ __forceinline__ int2 gl_sprout_fold_element(
    const int32_t* const* sh_u, const int32_t* const* sh_v, const Constants& fc, size_t idx) {
    return gl_shadow_reduce_pair(make_uint2(gl_shadow_fold_half(sh_u, sh_v, fc, idx, 0),
                                           gl_shadow_fold_half(sh_u, sh_v, fc, idx, 1)), fc.mask);
}

}
#endif
