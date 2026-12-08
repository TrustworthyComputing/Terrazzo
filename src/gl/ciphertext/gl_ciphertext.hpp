#ifndef GL_CIPHERTEXT_HPP
#define GL_CIPHERTEXT_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <complex>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "math/modarith.hpp"
#include "util/aligned_vector.hpp"

using Complex = std::complex<double>;
using Matrix  = MyVector<MyVector<Complex>>;

struct GLSplitModulusInfo {
    uint64_t modulus;
    uint64_t i_root;
    uint32_t i_root_shoup;
    uint64_t inv_two;
    uint32_t inv_two_shoup;
    uint64_t inv_two_i;
    uint32_t inv_two_i_shoup;
    uint64_t barrett;  // floor(2^64 / modulus)
};

inline std::pair<uint64_t, uint64_t> split_to_real_imag(uint64_t u, uint64_t v, const GLSplitModulusInfo& split) {
    const uint32_t q = static_cast<uint32_t>(split.modulus);
    return {
        mul_mod_shoup_u32(static_cast<uint32_t>(add_mod_q(u, v, q)), static_cast<uint32_t>(split.inv_two),
                          split.inv_two_shoup, q),
        mul_mod_shoup_u32(static_cast<uint32_t>(sub_mod_q(u, v, q)), static_cast<uint32_t>(split.inv_two_i),
                          split.inv_two_i_shoup, q),
    };
}

// The (u, v) = (re + i im, re - i im) residues of a signed pair.
inline std::pair<uint64_t, uint64_t> signed_to_split(std::pair<int64_t, int64_t> value, const GLSplitModulusInfo& split) {
    const uint32_t q = static_cast<uint32_t>(split.modulus);
    // The unsigned magnitude also handles INT64_MIN.
    const auto reduce = [&](int64_t x) {
        const uint64_t magnitude = x < 0 ? uint64_t{0} - static_cast<uint64_t>(x) : static_cast<uint64_t>(x);
        const uint64_t r = magnitude < q ? magnitude : barrett_reduce_u64(magnitude, q, split.barrett);
        return static_cast<uint32_t>(x < 0 && r != 0 ? q - r : r);
    };
    const uint32_t real = reduce(value.first);
    const uint64_t imag_i = mul_mod_shoup_u32(reduce(value.second), static_cast<uint32_t>(split.i_root),
                                              split.i_root_shoup, q);
    return {add_mod_q(real, imag_i, q), sub_mod_q(real, imag_i, q)};
}

template <typename S>
inline void signed_to_split_n(const S* re, const S* im, uint32_t* u, uint32_t* v, size_t count,
                              const GLSplitModulusInfo& split) {
    for (size_t k = 0; k < count; ++k) std::tie(u[k], v[k]) = signed_to_split({re[k], im[k]}, split);
}

// round(scale value) per part; 2^63 - 0.5 rounds out of range, while -2^63 is valid.
inline MyVector<std::pair<int64_t, int64_t>> gl_quantize_coefficients(std::span<const Complex> values, long double scale) {
    MyVector<std::pair<int64_t, int64_t>> rounded(values.size());
    bool overflow = false;
#pragma omp parallel for schedule(static) reduction(|| : overflow) if (values.size() >= 16384)
    for (size_t i = 0; i < values.size(); ++i) {
        const long double re = std::round(static_cast<long double>(values[i].real()) * scale);
        const long double im = std::round(static_cast<long double>(values[i].imag()) * scale);
        overflow |= !(re >= -0x1p63L && re < 0x1p63L && im >= -0x1p63L && im < 0x1p63L);
        if (!overflow) rounded[i] = {static_cast<int64_t>(re), static_cast<int64_t>(im)};
    }
    if (overflow) throw std::overflow_error("GL quantization: scaled coefficient is outside int64 range");
    return rounded;
}

// 32-bit residues (every prime is below 2^31).
struct GLPoly2D {
    size_t n, phi_p;
    MyVector<uint32_t> data;

    GLPoly2D(size_t n, size_t phi_p, bool zero = true)
        : n(n), phi_p(phi_p), data(zero ? MyVector<uint32_t>(n * phi_p, 0u) : MyVector<uint32_t>(n * phi_p)) {}
    uint32_t& operator()(size_t x, size_t r) { return data[x * phi_p + r]; }
    const uint32_t& operator()(size_t x, size_t r) const { return data[x * phi_p + r]; }
    size_t size() const { return data.size(); }
};

struct GLPoly3D {
    size_t n, phi_p;
    MyVector<GLPoly2D> u_slices, v_slices;

    GLPoly3D(size_t n, size_t phi_p, bool zero = true) : n(n), phi_p(phi_p) {
        u_slices.reserve(n), v_slices.reserve(n);
        for (size_t y = 0; y < n; ++y) u_slices.emplace_back(n, phi_p, zero), v_slices.emplace_back(n, phi_p, zero);
    }
    uint32_t& u(size_t x, size_t y, size_t r) { return u_slices[y](x, r); }
    const uint32_t& u(size_t x, size_t y, size_t r) const { return u_slices[y](x, r); }
    uint32_t& v(size_t x, size_t y, size_t r) { return v_slices[y](x, r); }
    const uint32_t& v(size_t x, size_t y, size_t r) const { return v_slices[y](x, r); }
    size_t size() const { return n * n * phi_p; }
};

// Axes in evaluation form, as bits W = 1, X = 2, Y = 4.
enum class GLDomain : uint8_t {
    Coeff = 0,
    EvalW = 1,
    EvalXW = 3,
    EvalXYW = 7,
};

struct GLMessageEncodingState {
    bool y_eval;
    bool x_eval;
    bool w_eval;

    static constexpr GLMessageEncodingState coeff() { return {false, false, false}; }
    static constexpr GLMessageEncodingState yx_only() { return {true, true, false}; }
    static constexpr GLMessageEncodingState xw() { return {false, true, true}; }
    static constexpr GLMessageEncodingState xyw() { return {true, true, true}; }
    friend bool operator==(const GLMessageEncodingState&, const GLMessageEncodingState&) = default;
};

inline bool gl_domain_has_w_eval(GLDomain domain) { return static_cast<uint8_t>(domain) & 1; }
inline bool gl_domain_has_x_eval(GLDomain domain) { return static_cast<uint8_t>(domain) & 2; }
inline bool gl_domain_has_y_eval(GLDomain domain) { return static_cast<uint8_t>(domain) & 4; }

// A plaintext's limbs.
using GLEncoding = MyVector<GLPoly3D>;

// A product with its binary exponent kept apart, so an exact scale past long double's range still converts.
struct GLScaledProduct {
    long double mantissa = 1.0L;
    int exponent = 0;

    void mul(long double factor) { normalize(mantissa * factor); }
    void div(long double divisor) { normalize(mantissa / divisor); }
    long double value() const { return std::ldexp(mantissa, exponent); }

private:
    void normalize(long double v) {
        int e = 0;
        mantissa = std::frexp(v, &e);
        exponent += e;
    }
};

// Exact scale 2^log2_shift prod(numerator) / prod(denominator), updated exactly by every rescale.
struct GLExactScale {
    // False on ungrafted ciphertexts: consumers then use the long double scale.
    bool configured = false;
    int64_t log2_shift = 0;
    std::vector<uint64_t> numerator_primes;  // sorted multiset of odd factors
    std::vector<uint64_t> denominator_primes;  // sorted multiset of odd divisors

    static GLExactScale pow2(int64_t log2_value) {
        GLExactScale scale;
        scale.configured = true;
        scale.log2_shift = log2_value;
        return scale;
    }

    void multiply_pow2(int64_t c) { log2_shift += c; }
    void multiply_prime(uint64_t q) { insert_cancelling(numerator_primes, denominator_primes, q); }
    void divide_prime(uint64_t q) { insert_cancelling(denominator_primes, numerator_primes, q); }
    GLExactScale multiply(const GLExactScale& rhs) const {
        if (!configured || !rhs.configured) return {};
        GLExactScale result = *this;
        result.multiply_pow2(rhs.log2_shift);
        for (const uint64_t q : rhs.numerator_primes) result.multiply_prime(q);
        for (const uint64_t q : rhs.denominator_primes) result.divide_prime(q);
        return result;
    }

    long double value() const {
        GLScaledProduct v{.exponent = static_cast<int>(log2_shift)};
        for (const uint64_t q : numerator_primes) v.mul(static_cast<long double>(q));
        for (const uint64_t q : denominator_primes) v.div(static_cast<long double>(q));
        return v.value();
    }

    friend bool operator==(const GLExactScale&, const GLExactScale&) = default;

private:
    static void insert_cancelling(std::vector<uint64_t>& into, std::vector<uint64_t>& against, uint64_t q) {
        const auto it = std::find(against.begin(), against.end(), q);
        if (it != against.end()) {
            against.erase(it);
            return;
        }
        into.insert(std::upper_bound(into.begin(), into.end(), q), q);
    }
};

#endif  // GL_CIPHERTEXT_HPP
