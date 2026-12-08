#ifndef GL_SPROUT_CAPACITY_HPP
#define GL_SPROUT_CAPACITY_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

inline constexpr size_t kGlMaxShadows = 4;

// Guard between the floating log2 bounds and the discrete CRT range.
inline constexpr long double kGlSproutCapacityGuardBits = 0.28L;

inline constexpr size_t kGlMaxSproutBits = 30;

// log2(prod(s_j) / 2).
inline long double gl_shadow_capacity_bits(const std::vector<uint64_t>& shadows) {
    long double bits = -1.0L;
    for (const uint64_t s : shadows) bits += std::log2(static_cast<long double>(s));
    return bits;
}

inline bool gl_sprout_capacity_is_safe(long double required_bits,
                                      long double capacity_bits) {
    return std::isfinite(required_bits) &&
           std::isfinite(capacity_bits) &&
           required_bits <= capacity_bits - kGlSproutCapacityGuardBits;
}

#endif  // GL_SPROUT_CAPACITY_HPP
