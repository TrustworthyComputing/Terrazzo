#include "gl_device_parameter_generation.hpp"
#include <gmp.h>
#include "util/throw_if.hpp"
#include "math/fft.hpp"
#include "math/modarith.hpp"

#include <algorithm>
#include <cstdlib>
#include <bit>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

uint64_t fast_rader_prime_modulus_factor(size_t n, size_t p) {
    if (n != 0 && p > std::numeric_limits<uint64_t>::max() / 4 / n) {
        throw std::overflow_error("GLParams: 4 * n * p overflows uint64_t");
    }
    return std::lcm(uint64_t{4} * n * p, uint64_t{rader_convolution_length(p - 1)});
}

namespace {

constexpr size_t kPBits = 31;

// Largest 128-bit-secure log2(PQ) by N and secret Hamming weight h (0: uniform ternary); ePrint 2026/279 and 2026/366
// (table source in the README). N = 64512, h = 1024: 128.17 bits at log PQ 1680. Rows: N = 2^12 to 2^16.
size_t rlwe_max_log_pq_128(size_t N, size_t h) {
    if (N == 64512 && h == 1024) return 1680;
    static constexpr size_t kWeights[] = {0, 32, 64, 128, 192, 256, 512, 1024, 2048};
    static constexpr size_t kBounds[][9] = {
        {0, 19, 57, 85, 96, 100, 104, 105, 106},
        {214, 37, 112, 167, 186, 196, 208, 211, 213},
        {430, 77, 227, 332, 367, 387, 415, 424, 428},
        {868, 162, 464, 665, 737, 771, 826, 851, 861},
        {1747, 345, 954, 1344, 1475, 1545, 1653, 1707, 1730},
    };
    for (size_t row = 5; row-- > 0;) {
        if (N < size_t{1} << (12 + row)) continue;
        for (size_t col = 0; col < 9; ++col) {
            if (kWeights[col] == h && kBounds[row][col] != 0) return kBounds[row][col];
        }
    }
    throw std::runtime_error(
        "no 128-bit log(PQ) bound for N=" + std::to_string(N) + " and secret Hamming weight " +
        std::to_string(h) + " (0 = uniform ternary; tabulated weights 32 to 2048)");
}

void validate_rlwe_log_pq_128(const std::string& label, size_t N, size_t log_q, size_t p_count, size_t h) {
    const size_t log_p = p_count * kPBits, max_log_pq = rlwe_max_log_pq_128(N, h);
    std::cout << label << ": total Q bits = " << log_q << ", total P bits = " << log_p
              << ", total PQ bits = " << log_q + log_p << ", 128-bit max = " << max_log_pq
              << ", secret = "
              << (h == 0 ? std::string("uniform ternary") : "fixed h=" + std::to_string(h) + " ternary")
              << " for N=" << N << '\n';
    if (log_q + log_p > max_log_pq) {
        throw std::runtime_error(
            label + ": log(PQ) bit budget " + std::to_string(log_q + log_p) +
            " exceeds 128-bit security bound " + std::to_string(max_log_pq) +
            " for N=" + std::to_string(N));
    }
}

}  // namespace

void gl_plan_keyswitch_p(GLParamsConfig& c, double headroom) {
    const size_t bound = rlwe_max_log_pq_128(2 * c.n * c.phi, c.dense_secret_key_hamming_weight);
    size_t level_q_bits = 0;
    for (size_t level = 0; headroom >= 0 && level < c.explicit_q_moduli.size(); ++level) {
        level_q_bits += std::bit_width(c.explicit_q_moduli[level]);
        const long double widest = gl_widest_gadget_digit_bits(c.explicit_q_moduli, level + 1, c.ks_dnum, c.graft.enabled,
                                                               c.graft.sprout_bits_for_level(level), c.gadget_q_cuts);
        size_t count = 0, cover = 0;
        long double bits = 0;
        for (; count < c.explicit_p_moduli.size() && bits + 1e-12L < widest + headroom;) {
            if (bits + 1e-12L < widest) ++cover;
            bits += std::log2(static_cast<long double>(c.explicit_p_moduli[count++]));
        }
        // Headroom may be trimmed to fit the security bound, never digit cover.
        while (count > std::max<size_t>(cover, 1) && level_q_bits + count * kPBits > bound) --count;
        c.keyswitch_p_counts.push_back(std::max<size_t>(count, 1));
    }
}

void gl_check_security(const GLParamsConfig& c) {
    const size_t ring = 2 * c.n * c.phi, limbs = c.explicit_q_moduli.size(), plimbs = c.explicit_p_moduli.size();
    throw_if(c.slice_x_p_count && (!c.cts_aks_p_count || !c.stc_transpose_p_count),
             "slice X: requires the CtS AKS and restricted StC banks");
    throw_if(c.cts_aks_p_count + c.slice_x_p_count > plimbs, "CtS AKS: invalid key configuration");
    if (const size_t qc = c.stc_transpose_q_count, pc = c.stc_transpose_p_count; pc) {
        // |lift(a)| <= q_count Q / 2, so n diagonals give |key error| <= n N q_count Q 39 / P < 1/2.
        throw_if(!qc || qc > limbs || pc > plimbs, "StC GHS: invalid basis");
        mpz_t required, auxiliary;
        mpz_init_set_ui(required, 4 * c.n * c.n * c.phi * qc * 39);
        mpz_init_set_ui(auxiliary, 1);
        for (size_t j = 0; j < qc; ++j) mpz_mul_ui(required, required, c.explicit_q_moduli[j]);
        for (size_t j = 0; j < pc; ++j) mpz_mul_ui(auxiliary, auxiliary, c.explicit_p_moduli[j]);
        const bool enough = mpz_cmp(auxiliary, required) > 0;
        mpz_clears(required, auxiliary, nullptr);
        throw_if(!enough, "StC GHS: P does not satisfy the deterministic key-error bound");
    }
    std::vector<size_t> q_bits;
    for (const uint64_t q : c.explicit_q_moduli) q_bits.push_back(std::bit_width(q));
    if (c.bts_keys) {
        validate_rlwe_log_pq_128("GLParams sparse entry", ring,
                                 std::accumulate(q_bits.begin(), q_bits.begin() + std::min(c.d2s_q_units, limbs), size_t{0}),
                                 std::min<size_t>(2, plimbs), 32);
    }
    std::pair<size_t, size_t> largest{0, 0};  // the largest key's (Q bits, P count)
    size_t largest_bits = 0;
    const auto key = [&](size_t q_count, size_t p_count) {
        const size_t bits = std::accumulate(q_bits.begin(), q_bits.begin() + q_count, p_count * kPBits);
        if (bits > largest_bits) largest = {bits - p_count * kPBits, p_count}, largest_bits = bits;
    };
    for (size_t level = 0; level < limbs; ++level)
        key(level + 1, level < c.keyswitch_p_counts.size() ? c.keyswitch_p_counts[level] : plimbs);
    if (c.cts_aks_p_count) key(limbs, c.cts_aks_p_count + c.slice_x_p_count);
    if (c.conjugate_transpose_key_level)
        key(c.conjugate_transpose_key_level ? *c.conjugate_transpose_key_level + 1 : limbs, plimbs);
    if (c.stc_transpose_p_count) key(c.stc_transpose_q_count, c.stc_transpose_p_count);
    validate_rlwe_log_pq_128("GLParams", ring, largest.first, largest.second, c.dense_secret_key_hamming_weight);
}

GLParams::GLParams(const GLParamsConfig& config)
    : GLParamsConfig(config), moduli(explicit_q_moduli.begin(), explicit_q_moduli.end()),
      ks_aux_moduli(explicit_p_moduli.begin(), explicit_p_moduli.end()) {
    if (enable_w_rotation_keys && !relin_only)  // the bank first: its baby steps stay contiguous
        for (size_t step = 1, b = bootstrap_w_bsgs_baby_step_count; step < phi; step += step < b ? 1 : b)
            w_rotations.push_back(static_cast<int64_t>(step));
    w_rotations.insert(w_rotations.end(), w_rot.begin(), w_rot.end());
}
