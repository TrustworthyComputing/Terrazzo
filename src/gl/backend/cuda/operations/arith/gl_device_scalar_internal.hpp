#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include "operations/core/gl_device_api.hpp"

namespace cuda_gl {

inline bool scales_close(long double lhs, long double rhs, long double rel_tol = 0x1p-45L) {
    if (!std::isfinite(lhs) || !std::isfinite(rhs)) return false;
    return std::abs(lhs - rhs) <= rel_tol * std::max<long double>({1.0L, std::abs(lhs), std::abs(rhs)});
}

inline bool scalar_is_integer(long double value) {
    return std::isfinite(value) && std::abs(value - std::round(value)) <= std::max(1.0L, std::abs(value)) * 0x1p-20L;
}

inline uint64_t rounded_long_double_mod(long double scaled, uint64_t modulus) {
    if (!std::isfinite(scaled)) {
        throw std::invalid_argument("cuda_gl arithmetic: non-finite scalar");
    }
    if (modulus == 0) {
        throw std::invalid_argument("cuda_gl arithmetic: zero scalar modulus");
    }
    const bool negative = scaled < 0.0L;
    const long double magnitude = std::abs(scaled);
    int exponent = 0;
    const long double fraction = std::frexp(magnitude, &exponent);
    constexpr int kDigits = std::numeric_limits<long double>::digits;
    uint64_t residue = 0;
    if (exponent < kDigits) {
        residue = static_cast<uint64_t>(std::round(magnitude)) % modulus;
    } else {
        const uint64_t significand = static_cast<uint64_t>(
            std::ldexp(fraction, kDigits));
        uint64_t power = 2 % modulus;
        uint64_t multiplier = 1 % modulus;
        size_t shift = static_cast<size_t>(exponent - kDigits);
        while (shift != 0) {
            if (shift & 1U) {
                multiplier = static_cast<uint64_t>(
                    static_cast<unsigned __int128>(multiplier) * power %
                    modulus);
            }
            power = static_cast<uint64_t>(
                static_cast<unsigned __int128>(power) * power % modulus);
            shift >>= 1U;
        }
        residue = static_cast<uint64_t>(
            static_cast<unsigned __int128>(significand % modulus) *
            multiplier % modulus);
    }
    return negative && residue != 0 ? modulus - residue : residue;
}

inline uint64_t rounded_scaled_real_mod_q(double value,
                                   long double scale,
                                   uint64_t q) {
    return rounded_long_double_mod(
        static_cast<long double>(value) * scale, q);
}

inline uint64_t rounded_scaled_real_sprout_low(double value,
                                        long double scale,
                                        size_t sprout_bits) {
    if (sprout_bits == 0) {
        return 0;
    }
    const long double scaled = static_cast<long double>(value) * scale;
    if (!std::isfinite(scaled)) {
        throw std::invalid_argument("cuda_gl arithmetic: non-finite sprout scalar");
    }
    return rounded_long_double_mod(scaled, uint64_t{1} << sprout_bits);
}

inline size_t sprout_low_magnitude_bits(uint64_t low, size_t sprout_bits) {
    if (sprout_bits == 0) return 0;
    const uint64_t modulus = uint64_t{1} << sprout_bits;
    const uint64_t mask = modulus - 1;
    low &= mask;
    const uint64_t magnitude = low > (modulus >> 1)
        ? modulus - low
        : low;
    return std::bit_width(magnitude);
}

inline uint64_t sprout_low_to_shadow(uint64_t low,
                              size_t sprout_bits,
                              uint64_t shadow_q) {
    if (sprout_bits == 0) return 0;
    const uint64_t modulus = uint64_t{1} << sprout_bits;
    const uint64_t mask = modulus - 1;
    low &= mask;
    int64_t centered = static_cast<int64_t>(low);
    if (centered > static_cast<int64_t>(modulus >> 1)) {
        centered -= static_cast<int64_t>(modulus);
    }
    if (centered >= 0) {
        return static_cast<uint64_t>(centered) % shadow_q;
    }
    const uint64_t mag = static_cast<uint64_t>(-centered) % shadow_q;
    return mag == 0 ? 0 : shadow_q - mag;
}

inline int32_t scalar_to_mont(GLDeviceContext& ctx,
                       size_t table_limb,
                       uint64_t canonical) {
    return gl_host_to_mont_centered(
        canonical % ctx.tables().host_mont(table_limb).q,
        ctx.tables().host_mont(table_limb));
}

inline uint64_t integer_scalar(long double scalar, const char* who) {
    if (!std::isfinite(scalar) || scalar < 1.0L) throw std::invalid_argument(std::string(who) + ": invalid scalar");
    const long double rounded = std::round(scalar);
    if (std::abs(scalar - rounded) > std::max<long double>(1.0L, std::abs(scalar)) * 0x1p-20L)
        throw std::invalid_argument(std::string(who) + ": scalar " + std::to_string(static_cast<double>(scalar)) +
                                    " is not integral");
    if (rounded >
        static_cast<long double>(std::numeric_limits<uint64_t>::max())) {
        throw std::invalid_argument(std::string(who) + ": scalar exceeds uint64");
    }
    return static_cast<uint64_t>(rounded);
}

inline int32_t gl_device_dual_real_i_mont(
    GLDeviceContext& ctx, size_t limb, size_t part, bool negate) {
    const auto& split = ctx.tables().split_info(limb);
    const uint64_t root = (part == 0) != negate || split.i_root == 0
        ? split.i_root : split.modulus - split.i_root;
    return gl_host_to_mont_centered(root, ctx.tables().host_mont(limb));
}

}  // namespace cuda_gl
