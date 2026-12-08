#ifndef MODARITH_HPP
#define MODARITH_HPP

// Host modular arithmetic: every prime is below 2^31, so residues are 32-bit; 64-bit helpers serve table generation.

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

// a mod q from mu = floor(2^64 / q), odd q.
inline uint64_t barrett_reduce_u64(uint64_t a, uint64_t q, uint64_t mu) {
    const uint64_t res = a - static_cast<uint64_t>((static_cast<__uint128_t>(a) * mu) >> 64) * q;
    return res >= q ? res - q : res;
}

inline uint64_t naive_mul_mod_u64(uint64_t a, uint64_t b, uint64_t q) {
    return static_cast<uint64_t>(static_cast<__uint128_t>(a) * b % q);
}

inline uint64_t add_mod_q(uint64_t a, uint64_t b, uint64_t q) {
    const uint64_t res = a + b;
    return res >= q ? res - q : res;
}

inline uint64_t sub_mod_q(uint64_t a, uint64_t b, uint64_t q) {
    return a - b + (a < b ? q : 0);
}

// In (-q/2, q/2].
inline int64_t center_mod_q(uint64_t value, uint64_t q) {
    return value > (q >> 1) ? -static_cast<int64_t>(q - value) : static_cast<int64_t>(value);
}

inline uint64_t powmod(uint64_t a, uint64_t b, uint64_t m) {
    a %= m;
    uint64_t res = 1;
    for (; b > 0; b >>= 1) {
        if (b & 1) res = naive_mul_mod_u64(res, a, m);
        a = naive_mul_mod_u64(a, a, m);
    }
    return res;
}

// a^-1 modulo the prime m.
inline uint64_t mod_inverse(uint64_t a, uint64_t m) { return powmod(a, m - 2, m); }

inline uint64_t inverse_mod_pow2(uint64_t a, size_t bits) {
    if ((a & 1) == 0) throw std::invalid_argument("inverse_mod_pow2: operand must be odd");
    uint64_t inv = a;
    for (int i = 0; i < 6; ++i) inv *= 2 - a * inv;
    return bits >= 64 ? inv : (inv & ((uint64_t{1} << bits) - 1));
}

template <class F>
inline uint64_t product_mod_pow2(size_t count, F&& factor, size_t bits) {
    uint64_t product = 1;
    for (size_t i = 0; i < count; ++i) product *= factor(i);
    return product & ((uint64_t{1} << bits) - 1);
}

// Deterministic Miller-Rabin below 2^32 (bases 2, 7 and 61).
inline bool is_prime_u32(uint32_t v) {
    if (v < 2) return false;
    for (const uint32_t small : {2u, 3u, 5u, 7u, 61u})
        if (v % small == 0) return v == small;
    uint64_t d = v - 1;
    int s = 0;
    for (; (d & 1) == 0; d >>= 1) ++s;
    for (const uint64_t a : {2u, 7u, 61u}) {
        uint64_t x = powmod(a, d, v);
        bool pass = x == 1 || x == v - 1;
        for (int i = 1; i < s && !pass; ++i) pass = (x = x * x % v) == v - 1;
        if (!pass) return false;
    }
    return true;
}

inline uint64_t primitive_root_mod_prime(uint64_t p) {
    std::vector<uint64_t> factors;  // the primes dividing p - 1
    for (uint64_t d = 2, v = p - 1; v > 1; ++d) {
        if (d * d > v) d = v;
        if (v % d != 0) continue;
        factors.push_back(d);
        while (v % d == 0) v /= d;
    }
    for (uint64_t candidate = 2; candidate < p; ++candidate) {
        if (std::none_of(factors.begin(), factors.end(),
                         [&](uint64_t factor) { return powmod(candidate, (p - 1) / factor, p) == 1; }))
            return candidate;
    }
    throw std::runtime_error("Failed to find primitive root modulo prime");
}

// phi itself when a power of two, else the power of two covering 2 phi - 1.
inline size_t rader_convolution_length(size_t phi) {
    return std::has_single_bit(phi) ? phi : std::bit_ceil(2 * phi - 1);
}

// Canonical inputs keep every sum and Shoup remainder below 2q, so one 32-bit word suffices.

// floor(value * 2^32 / modulus)
inline uint32_t compute_shoup_u32(uint32_t value, uint32_t modulus) {
    if (modulus < 2 || modulus >= (uint32_t{1} << 31) || value >= modulus)
        throw std::invalid_argument("compute_shoup_u32: a canonical value modulo 2 <= q < 2^31");
    return static_cast<uint32_t>((static_cast<uint64_t>(value) << 32) / modulus);
}

inline uint32_t mul_mod_shoup_u32(uint32_t value, uint32_t multiplier, uint32_t multiplier_shoup, uint32_t modulus) {
    const uint64_t quotient = (static_cast<uint64_t>(value) * multiplier_shoup) >> 32;
    const uint64_t result = static_cast<uint64_t>(value) * multiplier - quotient * modulus;
    return static_cast<uint32_t>(result >= modulus ? result - modulus : result);
}

#endif  // MODARITH_HPP
