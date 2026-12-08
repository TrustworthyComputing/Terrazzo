#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <cstddef>

#include "math/modular/smod.cuh"
#include "gl/parameters/gl_sprout_capacity.hpp"
#include "math/crt/gl_shadow_crt.cuh"
#include "math/ntt/gl_ntt_y_tile.cuh"

namespace cuda_gl {

__device__ __forceinline__ void store_shadow_split(int2 g, int32_t* const* u, int32_t* const* v,
    int count, size_t idx, const GLModUpDst* destinations, const GLLimbTables* limbs) {
    for (int j = 0; j < count; ++j) {
        if (u[j] == nullptr) continue;
        const auto dst = destinations[j];
        const int2 uv = gl_ks_resplit_value(g.x, g.y, dst, limbs[dst.limb].smod);
        u[j][idx] = uv.x;
        v[j][idx] = uv.y;
    }
}

// The centered residue of an int64 sum, by a Barrett reduction of its magnitude.
__device__ __forceinline__ int32_t gl_raw_bconv_finish_centered(
    int64_t accumulator, uint32_t modulus, uint64_t multiplier) {
    const bool negative = accumulator < 0;
    const uint64_t magnitude = negative
        ? uint64_t{0} - static_cast<uint64_t>(accumulator)
        : static_cast<uint64_t>(accumulator);
    uint64_t remainder = magnitude - __umul64hi(magnitude, multiplier) * static_cast<uint64_t>(modulus);
    if (remainder >= modulus) remainder -= modulus;
    int32_t centered = static_cast<int32_t>(remainder);
    if (centered > static_cast<int32_t>(modulus >> 1))
        centered -= static_cast<int32_t>(modulus);
    return negative ? -centered : centered;
}

template <class Target>
__device__ __forceinline__ void gl_keymult_add_direct(
    const Target& tg, const GLSModConst& c, size_t i, size_t source_i,
    int32_t& cb, int32_t& ca, size_t ri) {
    if (tg.direct.l0 == nullptr) return;
    const int32_t l0 = __ldcs(tg.direct.l0 + source_i);
    const int32_t l1 = tg.direct.l1 != nullptr
        ? __ldcs(tg.direct.l1 + source_i) : 0;
    int32_t v0 = l0;
    int32_t v1 = l1;
    if (tg.direct.r0 != nullptr) {
        if (tg.direct.square) {
            v0 = smul(l0, l0, c.q, c.q_inv);
            const int32_t cross = smul(l0, l1, c.q, c.q_inv);
            v1 = cnorm(cross + cross, c.q);
        } else {
            const int32_t r0 = __ldcs(tg.direct.r0 + ri);
            const int32_t r1 = __ldcs(tg.direct.r1 + ri);
            v0 = smul(l0, r0, c.q, c.q_inv);
            v1 = cnorm(smul(l0, r1, c.q, c.q_inv) + smul(l1, r0, c.q, c.q_inv), c.q);
        }
        // Products are already centered; a unit factor needs no reduction.
        if (tg.direct.factor_mont != c.one_mont) {
            v0 = smul(v0, tg.direct.factor_mont, c.q, c.q_inv);
            v1 = smul(v1, tg.direct.factor_mont, c.q, c.q_inv);
        }
    }
    if (tg.direct.c0 != nullptr) {
        v0 = cnorm(v0 + smul(__ldcs(tg.direct.c0 + i), tg.direct.correction_mont, c.q, c.q_inv), c.q);
        v1 = cnorm(v1 + smul(__ldcs(tg.direct.c1 + i), tg.direct.correction_mont, c.q, c.q_inv), c.q);
    }
    if (tg.direct.constant_mont != 0) {
        v0 = cnorm(v0 + tg.direct.constant_mont, c.q);
    }
    cb = cnorm(cb + smul(v0, tg.direct.p_mont, c.q, c.q_inv), c.q);
    ca = cnorm(ca + smul(v1, tg.direct.p_mont, c.q, c.q_inv), c.q);
}

}  // namespace cuda_gl
