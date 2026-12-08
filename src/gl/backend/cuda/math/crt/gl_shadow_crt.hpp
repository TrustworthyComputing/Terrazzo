#ifndef CUDA_GL_SHADOW_CRT_HPP
#define CUDA_GL_SHADOW_CRT_HPP

#include <span>
#include "math/crt/gl_shadow_crt_consts.hpp"
#include "gl/ciphertext/gl_ciphertext.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/modarith.hpp"

namespace cuda_gl {
inline std::optional<size_t> gl_certified_shadow_prefix(const GLShadowCrtConsts& fc, double bits) {
    long double capacity = -1.0L;
    for (int j = 0; j < fc.shadow_count; ++j) {
        capacity += std::log2(static_cast<long double>(fc.q[j]));
        if (gl_sprout_capacity_is_safe(bits, capacity)) return j + 1;
    }
    return std::nullopt;
}

inline GLShadowCrtConsts gl_make_shadow_crt_consts(
    const GLNTTTables& tables, std::span<const uint32_t> shadow_limbs,
    size_t sprout_bits) {
    if (sprout_bits > 31) throw std::invalid_argument("GPU shadow CRT mask exceeds 31 bits");
    if (shadow_limbs.size() < 2 || shadow_limbs.size() > kGlMaxShadows) {
        throw std::invalid_argument("gl_keyswitch: bad shadow count");
    }
    GLShadowCrtConsts fc;
    fc.shadow_count = static_cast<int>(shadow_limbs.size());
    unsigned __int128 prefix = 1;
    for (size_t j = 0; j < shadow_limbs.size(); ++j) {
        const uint64_t q = tables.modulus(shadow_limbs[j]);
        fc.q[j] = static_cast<int32_t>(q);
        fc.q_inv[j] = tables.smod(shadow_limbs[j]).q_inv;
        fc.reciprocal[j] = static_cast<float>(1.0 / static_cast<double>(q));
        prefix *= q;
        fc.product_low[j] = static_cast<uint32_t>(prefix);
        for (size_t i = 0; i <= j; ++i) {
            const auto& src = tables.split_info(shadow_limbs[i]);
            const uint64_t p = src.modulus;
            const unsigned __int128 hat = prefix / p;
            const uint64_t inverse = mod_inverse(static_cast<uint64_t>(hat % p), p);
            fc.hat_low[j][i] = static_cast<uint32_t>(hat);
            fc.inv_two_hat[j][i] = gl_host_centered(naive_mul_mod_u64(src.inv_two, inverse, p), p);
            fc.inv_two_i_hat[j][i] = gl_host_centered(naive_mul_mod_u64(src.inv_two_i, inverse, p), p);
        }
    }
    fc.mask = (uint64_t{1} << sprout_bits) - 1;
    return fc;
}
}
#endif
