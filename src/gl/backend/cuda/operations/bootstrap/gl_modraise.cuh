#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {

inline constexpr size_t kGlModRaiseMaxBase = 2;
inline constexpr size_t kGlCtsFinishMaxPlanes = 256;

struct GLModRaiseBase {
    int32_t  q[kGlModRaiseMaxBase] = {};
    uint32_t q_inv[kGlModRaiseMaxBase] = {};
    int32_t  inv_two[kGlModRaiseMaxBase] = {};  // (u+v)/2 weight
    int32_t  inv_two_i[kGlModRaiseMaxBase] = {};  // (u-v)/(2i) weight
    int32_t  garner_mont = 0;  // (q0^-1 mod q1) * R mod q1, centered
    bool single_subtract = false;  // certified q[0] < 2*q[1]
    uint64_t modulus = 0;  // Q0 = prod q_i
    uint64_t half = 0;
    const int32_t* src[2][kGlModRaiseMaxBase][2] = {};
};

struct GLCtSFinishTarget {
    int32_t* out = nullptr;
    int32_t r2 = 0;  // R^2 mod q, centered
    int32_t r3 = 0;  // R^3 mod q, centered
    int32_t i_root = 0;  // i_root * R mod q, centered, signed per part
    uint32_t limb = 0;
    uint32_t part = 0;
};

void gl_device_ntt_w127_expand(std::span<const GLCtSFinishTarget> targets, const int64_t* quotient,
                               const GLNTTTables& tables);
void launch_ctsx_wide(const GLModRaiseBase& base, int comp, int64_t* lifted,
    const int64_t* weights, uint64_t divisor, int64_t* quotient, size_t n, size_t phi);
void launch_ctsx_expand(const int64_t* quotient, const std::vector<GLCtSFinishTarget>& targets,
                        const GLNTTTables& tables);

#ifdef __CUDACC__

__device__ __forceinline__ int64_t gl_mr_garner(int32_t r0,
                                                int32_t r1,
                                                const GLModRaiseBase& b) {
    const int32_t q1 = b.q[1];
    const uint32_t qi1 = b.q_inv[1];
    const uint32_t r0c =
        (r0 < 0) ? static_cast<uint32_t>(r0 + b.q[0]) : static_cast<uint32_t>(r0);
    const uint32_t reduced = b.single_subtract
        ? r0c - (r0c >= static_cast<uint32_t>(q1) ? q1 : 0)
        : r0c % static_cast<uint32_t>(q1);
    // Both operands are centered, so their difference fits int32 for q1 < 2^31.
    const int32_t d = cnorm(r1 - cnorm(static_cast<int32_t>(reduced), q1), q1);
    const int32_t t = smul(d, b.garner_mont, q1, qi1);
    const uint32_t tc =
        (t < 0) ? static_cast<uint32_t>(t + q1) : static_cast<uint32_t>(t);
    const uint64_t x = static_cast<uint64_t>(r0c) +
                       static_cast<uint64_t>(b.q[0]) * static_cast<uint64_t>(tc);
    return (x > b.half) ? (static_cast<int64_t>(x) - static_cast<int64_t>(b.modulus))
                        : static_cast<int64_t>(x);
}

__device__ __forceinline__ void gl_mr_lift(const GLModRaiseBase& b,
                                           uint32_t comp,
                                           size_t off,
                                           int64_t& x_re,
                                           int64_t& x_im) {
    const int32_t q0 = b.q[0];
    const uint32_t qi0 = b.q_inv[0];
    const int32_t u0 = __ldcs(b.src[comp][0][0] + off);
    const int32_t v0 = __ldcs(b.src[comp][0][1] + off);
    const int32_t re0 = smul(u0 + v0, b.inv_two[0], q0, qi0);
    const int32_t im0 = smul(u0 - v0, b.inv_two_i[0], q0, qi0);
    const int32_t q1 = b.q[1];
    const uint32_t qi1 = b.q_inv[1];
    const int32_t u1 = __ldcs(b.src[comp][1][0] + off);
    const int32_t v1 = __ldcs(b.src[comp][1][1] + off);
    const int32_t re1 = smul(u1 + v1, b.inv_two[1], q1, qi1);
    const int32_t im1 = smul(u1 - v1, b.inv_two_i[1], q1, qi1);
    x_re = gl_mr_garner(re0, re1, b);
    x_im = gl_mr_garner(im0, im1, b);
}

__device__ __forceinline__ int32_t gl_mr_plain_to_mont(
    int64_t x,
    int32_t q,
    uint32_t q_inv,
    int32_t r2,
    int32_t r3) {
    const uint64_t magnitude = x < 0
        ? static_cast<uint64_t>(-(x + 1)) + 1
        : static_cast<uint64_t>(x);
    const uint64_t smred_limit = static_cast<uint64_t>(q) << 31;
    if (magnitude < smred_limit) {
        return smul(smred(x, q, q_inv), r3, q, q_inv);
    }
    const int32_t reduced = static_cast<int32_t>(x % q);
    return smul(reduced, r2, q, q_inv);
}

__device__ __forceinline__ int32_t gl_mr_reduce_split(int64_t x_re,
                                                      int64_t x_im,
                                                      int32_t q,
                                                      uint32_t q_inv,
                                                      int32_t r2,
                                                      int32_t r3,
                                                      int32_t i_root) {
    const int32_t re = gl_mr_plain_to_mont(x_re, q, q_inv, r2, r3);
    const int32_t im = gl_mr_plain_to_mont(x_im, q, q_inv, r2, r3);
    return cnorm(re + smul(im, i_root, q, q_inv), q);
}

#endif

}  // namespace cuda_gl
