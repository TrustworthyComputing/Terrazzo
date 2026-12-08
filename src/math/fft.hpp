#ifndef FFT_HPP
#define FFT_HPP

// The clear transforms of encoding: power-of-two FFTs and the prime-p W DFT through Rader's convolution.

#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include "math/modarith.hpp"
#include "util/aligned_vector.hpp"

inline size_t reverse_bits(size_t value, size_t width) {
    size_t result = 0;
    for (size_t i = 0; i < width; i++) {
        result = (result << 1) | (value & 1);
        value >>= 1;
    }
    return result;
}

inline MyVector<size_t> build_bit_reverse_permutation(size_t n) {
    if (!std::has_single_bit(n)) throw std::invalid_argument("bit reversal needs a power-of-two length");
    const size_t width = static_cast<size_t>(std::countr_zero(n));
    MyVector<size_t> perm(n);
    for (size_t i = 0; i < n; ++i) perm[i] = reverse_bits(i, width);
    return perm;
}

template <typename T>
inline void bit_reverse_permute_inplace(MyVector<T>& values, const MyVector<size_t>& bit_reverse) {
    for (size_t i = 0; i < values.size(); ++i) {
        const size_t j = bit_reverse[i];
        if (i < j) std::swap(values[i], values[j]);
    }
}

// Entry m + i holds w^(rev(i) N / 2m) of butterfly group i of the stage with m groups.
template <class T, class Mul>
MyVector<T> bit_reversed_stage_powers(size_t N, T w, T one, Mul mul) {
    MyVector<T> twiddles(N, one);
    if (N == 1) return twiddles;
    MyVector<T> stage_powers(N >> 1);
    stage_powers[0] = one;
    for (size_t i = 1; i < (N >> 1); ++i) stage_powers[i] = mul(stage_powers[i - 1], w);
    for (size_t m = 1; m < N; m <<= 1) {
        const size_t step = N / (m << 1);
        const size_t stage_bits = static_cast<size_t>(std::countr_zero(m));
        for (size_t i = 0; i < m; ++i) twiddles[m + i] = stage_powers[reverse_bits(i, stage_bits) * step];
    }
    return twiddles;
}

// g^i and g^-i mod p for i < p - 1, g the smallest primitive root of the odd prime p.
inline std::pair<MyVector<size_t>, MyVector<size_t>> rader_generator_powers(size_t p) {
    if (p < 3 || !is_prime_u32(static_cast<uint32_t>(p))) throw std::invalid_argument("Rader: p must be an odd prime");
    const uint64_t g = primitive_root_mod_prime(p), g_inverse = powmod(g, p - 2, p);
    std::pair<MyVector<size_t>, MyVector<size_t>> powers;
    for (size_t i = 0, cur = 1, inv = 1; i + 1 < p; ++i, cur = cur * g % p, inv = inv * g_inverse % p)
        powers.first.push_back(cur), powers.second.push_back(inv);
    return powers;
}

MyVector<std::complex<double>> fft_twiddles(size_t N, bool inverse, std::complex<double> alpha = 1.0);

// The DIT takes natural order to bit-reversed, the DIF bit-reversed to natural, scaled by scale / N.
void fft_dit(MyVector<std::complex<double>>& x, const MyVector<std::complex<double>>& twiddles, size_t N);
void ifft_dif(MyVector<std::complex<double>>& x, const MyVector<std::complex<double>>& twiddles, size_t N,
              double scale);

struct GLRaderFFTPlan {
    size_t p;
    MyVector<size_t> generator_powers;
    MyVector<size_t> inverse_generator_powers;
    MyVector<std::complex<double>> primitive_root_powers;
    MyVector<std::complex<double>> convolution_twiddle_fft;
    MyVector<std::complex<double>> convolution_twiddle_ifft;
    MyVector<std::complex<double>> forward_kernel_fft;
    MyVector<std::complex<double>> inverse_kernel_fft;
};

GLRaderFFTPlan generate_rader_fft_plan(size_t p);
void rader_fft_line(std::complex<double>* values, const GLRaderFFTPlan& plan, bool inverse);

#endif  // FFT_HPP
