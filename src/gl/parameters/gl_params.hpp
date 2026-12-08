#ifndef GL_PARAMS_HPP
#define GL_PARAMS_HPP

#include "gl_sprout_capacity.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "util/aligned_vector.hpp"

// lcm(4np, Rader convolution length).
uint64_t fast_rader_prime_modulus_factor(size_t n, size_t p);

inline constexpr double kGlErrorStddev = 3.19;

// Grafting: modulus Q_l 2^sprout_bits, the sprout computed on shadow primes outside Q and P.
struct GLSproutConfig {
    bool enabled = false;
    std::vector<uint8_t> sprout_bits_by_level;
    uint8_t top_sprout_bits = 0;
    std::vector<uint64_t> shadow_moduli;

    size_t sprout_bits_for_level(size_t level) const {
        return enabled && level < sprout_bits_by_level.size() ? sprout_bits_by_level[level] : 0;
    }
};

struct GLBigKeyBoundary {
    size_t level;
    uint8_t sprout_bits;
};

// Defaults: the log N 16 bootstrap.
struct GLBootstrapShape {
    size_t q0_bits = 60, stc_bits = 58, cts_bits = 58, mod1_bits = 58;
    int mod1_k = 20;
    size_t mod1_degree = 24, mod1_double_angle = 4, log_message_ratio = 12;
    size_t gadget_digits = 3, dense_hamming_weight = 1024;
    size_t w_bsgs_babies = 0;  // 0: the device's choice
    size_t mod1_depth() const { return std::bit_width(mod1_degree) + mod1_double_angle; }
};

struct GLMatmulLevels {
    size_t input = 0;
    size_t output = 0;
    bool operator==(const GLMatmulLevels&) const = default;
};

struct GLInterval {
    double lo = -1.0;
    double hi = 1.0;
    bool normalize = false;
    bool operator==(const GLInterval&) const = default;
};

struct GLRequirements {
    std::vector<int64_t> x_rotations;
    std::vector<int64_t> w_rotations;
    // Highest use in logical levels (unset: the application top).
    std::optional<size_t> relinearization_level, conjugation_level;
    std::map<int64_t, size_t> x_rotation_levels, w_rotation_levels;
    std::vector<size_t> conj_transposes;
    std::vector<GLMatmulLevels> ccmm;
    std::vector<GLInterval> bootstrap_intervals;
    std::vector<size_t> bootstrap_levels;
    bool conjugation = true;
    bool relinearization = true;
    bool slice_bootstrap = false;
    bool public_key = false;
};

struct GLParamsRequest {
    size_t n = 128;
    size_t p = 257;
    size_t mult_depth = 3;
    size_t log_scale = 35;
    bool bootstrap = false;
    GLRequirements requirements;
    std::optional<double> p_headroom_bits;
    GLBootstrapShape bootstrap_shape;
    // Benches: keys and drivers of one physical level only (relinearization), and Y slices per product tile.
    std::optional<size_t> prepared_level;
    size_t product_tile_extent = 2;
};

struct GLParamsConfig {
    size_t n = 128;
    size_t p = 257;
    size_t phi = 256;
    // 0: uniform ternary; otherwise the fixed Hamming weight.
    size_t dense_secret_key_hamming_weight = 0;
    double log_scale = 28.0;
    long double scale = 0.0L;
    size_t ks_dnum = 3;
    MyVector<int64_t> x_rot, w_rot;
    // Codes: -2 relinearization, -1 conjugation, otherwise x + n * w.
    std::map<int64_t, size_t> small_key_levels;
    bool bts_keys = false;
    bool small_conjugation_key = true;
    bool small_relinearization_key = true;
    // Top levels of the big keys: SYinv (conjugate transposes and CCMMs) and the CCMM's K2.
    std::optional<size_t> conjugate_transpose_key_level, matmul_relin_key_level;
    size_t d2s_q_units = 2;
    size_t cts_aks_p_count = 0;
    size_t slice_x_p_count = 0;
    // Leading P primes per level's keyswitch (empty: all of P).
    std::vector<size_t> keyswitch_p_counts;
    size_t stc_transpose_q_count = 0, stc_transpose_p_count = 0;
    std::vector<uint64_t> explicit_q_moduli;
    std::vector<uint64_t> explicit_p_moduli;
    std::vector<uint32_t> gadget_q_cuts;
    GLSproutConfig graft;
    bool enable_w_rotation_keys = false;
    size_t bootstrap_w_bsgs_baby_step_count = 256;
    bool relin_only = false;
    std::optional<std::map<int64_t, size_t>> application_rotation_levels;
    size_t product_tile_extent = 2;
    std::vector<GLBigKeyBoundary> ctct_matmul_levels;
    std::vector<GLBigKeyBoundary> conj_transpose_levels;
    std::vector<size_t> bootstrap_output_levels;
    std::optional<size_t> prepared_level;
    // Logical boundaries bottom-up, Q count and sprout: q0, the application levels, and for a bootstrap (mult levels
    // nonzero) the StC input before them and Mod1 and CtS after them.
    std::vector<size_t> level_q_counts;
    std::vector<uint8_t> level_sprout_bits;
    size_t bootstrap_mult_levels = 0;
    GLBootstrapShape bootstrap_shape;
    bool public_key = false;

    size_t effective_top_sprout_bits() const { return graft.enabled ? graft.top_sprout_bits : 0; }
};

// The planned parameters of a request: chain, bases, keys and levels, checked against the 128-bit bound.
GLParamsConfig gl_cuda_params(const GLParamsRequest& request);

class GLParams : private GLParamsConfig {
public:
    explicit GLParams(const GLParamsConfig& config);
    size_t getN() const { return n; }
    size_t getP() const { return p; }
    size_t getPhi() const { return phi; }
    size_t getLogScale() const { return static_cast<size_t>(std::llround(log_scale)); }
    size_t getDenseSecretKeyHammingWeight() const { return dense_secret_key_hamming_weight; }
    size_t getSparseSecretKeyHammingWeight() const { return 32; }
    long double getScale() const { return scale; }
    double getNoiseStddev() const { return kGlErrorStddev; }
    size_t getMaxLevel() const { return moduli.empty() ? 0 : moduli.size() - 1; }
    size_t getDnum() const { return ks_dnum; }
    const std::vector<uint32_t>& getGadgetCuts() const { return gadget_q_cuts; }
    size_t getDenseToSparseQUnits() const { return d2s_q_units; }
    const MyVector<uint64_t>& getModuli() const { return moduli; }
    const MyVector<uint64_t>& getKSAuxModuli() const { return ks_aux_moduli; }
    size_t getKeyswitchPCount(size_t level) const {
        return level < keyswitch_p_counts.size() ? keyswitch_p_counts[level] : ks_aux_moduli.size();
    }
    size_t getKeyswitchPTop(size_t level) const {
        size_t top = level;
        while (top < getMaxLevel() && getKeyswitchPCount(top + 1) == getKeyswitchPCount(level)) ++top;
        return top;
    }
    size_t smallKeyLevel(int64_t code) const {
        const auto it = small_key_levels.find(code);
        return it == small_key_levels.end() ? getMaxLevel() : it->second;
    }
    const MyVector<int64_t>& getXRotations() const { return x_rot; }
    const MyVector<int64_t>& getWRotations() const { return w_rotations; }

    bool sproutEnabled() const { return graft.enabled; }
    const GLSproutConfig& getSproutConfig() const { return graft; }
    size_t getSproutBits(size_t level) const { return graft.sprout_bits_for_level(level); }
    const std::vector<uint64_t>& getShadowModuli() const { return graft.shadow_moduli; }

    using GLParamsConfig::bts_keys,
        GLParamsConfig::small_conjugation_key, GLParamsConfig::small_relinearization_key,
        GLParamsConfig::matmul_relin_key_level, GLParamsConfig::conjugate_transpose_key_level,
        GLParamsConfig::cts_aks_p_count, GLParamsConfig::slice_x_p_count,
        GLParamsConfig::stc_transpose_q_count,
        GLParamsConfig::stc_transpose_p_count, GLParamsConfig::application_rotation_levels,
        GLParamsConfig::small_key_levels;

private:
    MyVector<uint64_t> moduli, ks_aux_moduli;
    MyVector<int64_t> w_rotations;  // the W BSGS bank, then the requested steps
};

// Q positions of each gadget digit at active_q_count limbs: explicit cuts or by limb count.
inline std::vector<std::vector<uint32_t>> gl_hybrid_gadget_digits(
    size_t max_q_count,
    size_t active_q_count,
    size_t dnum,
    bool graft,
    const std::vector<uint32_t>& explicit_cuts = {}) {
    if (max_q_count == 0 || active_q_count == 0 ||
        active_q_count > max_q_count || dnum == 0) {
        throw std::invalid_argument(
            "gl_hybrid_gadget_digits: invalid Q/dnum shape");
    }
    std::vector<size_t> cuts(explicit_cuts.begin(), explicit_cuts.end());
    if (!cuts.empty()) {
        if (cuts.front() != 0 || cuts.back() != max_q_count || cuts.size() - 1 > dnum ||
            !std::is_sorted(cuts.begin(), cuts.end()) || std::adjacent_find(cuts.begin(), cuts.end()) != cuts.end())
            throw std::invalid_argument("gl_hybrid_gadget_digits: invalid explicit digit cuts");
    } else {
        const bool slot = graft && max_q_count % dnum != 0;
        const size_t factors = max_q_count + (slot ? 1 : 0), width = (factors + dnum - 1) / dnum;
        const size_t digits = std::min(dnum, (factors + width - 1) / width);
        for (size_t d = 0; d < digits; ++d) cuts.push_back(slot ? std::max<size_t>(d * width, 1) - 1 : d * width);
        cuts.push_back(max_q_count);
    }
    std::vector<std::vector<uint32_t>> digits;
    for (size_t d = 0; d + 1 < cuts.size() && cuts[d] < active_q_count; ++d) {
        auto& digit = digits.emplace_back();
        for (size_t q = cuts[d]; q < std::min(cuts[d + 1], active_q_count); ++q) digit.push_back(static_cast<uint32_t>(q));
    }
    return digits;
}

inline long double gl_widest_gadget_digit_bits(const std::vector<uint64_t>& q, size_t active_q_count, size_t dnum,
                                               bool graft, size_t sprout_bits, const std::vector<uint32_t>& cuts) {
    long double widest = 0.0L;
    const auto digits = gl_hybrid_gadget_digits(q.size(), active_q_count, dnum, graft, cuts);
    for (size_t d = 0; d < digits.size(); ++d) {
        long double bits = d ? 0.0L : static_cast<long double>(sprout_bits);
        for (const uint32_t i : digits[d]) bits += std::log2(static_cast<long double>(q[i]));
        widest = std::max(widest, bits);
    }
    return widest;
}

inline std::vector<std::vector<uint32_t>> gl_hybrid_gadget_digits(const GLParams& params, size_t active_q_count) {
    return gl_hybrid_gadget_digits(params.getModuli().size(), active_q_count, params.getDnum(),
                                   params.sproutEnabled(), params.getGadgetCuts());
}

#endif  // GL_PARAMS_HPP
