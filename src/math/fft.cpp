#include "math/fft.hpp"

#include <cmath>
#include <numbers>
#include <tuple>

using Complex = std::complex<double>;

MyVector<Complex> fft_twiddles(size_t N, bool inverse, Complex alpha) {
    const double angle = (inverse ? 2.0 : -2.0) * std::numbers::pi / static_cast<double>(N);
    MyVector<Complex> tw = bit_reversed_stage_powers(N, Complex(std::cos(angle), std::sin(angle)), Complex(1.0, 0.0),
                                                     [](Complex a, Complex b) { return a * b; });
    if (alpha == Complex(1.0, 0.0)) return tw;
    MyVector<Complex> alpha_pows(N);
    alpha_pows[0] = Complex(1.0, 0.0);
    const Complex step = inverse ? std::conj(alpha) : alpha;
    for (size_t j = 1; j < N; ++j) alpha_pows[j] = alpha_pows[j - 1] * step;
    for (size_t m = 1; m < N; m <<= 1)
        for (size_t i = 0; i < m; ++i) tw[m + i] *= alpha_pows[N / (2 * m)];
    return tw;
}

void fft_dit(MyVector<Complex>& x, const MyVector<Complex>& twiddles, size_t N) {
    for (size_t m = 1, k = N >> 1; m < N; m <<= 1, k >>= 1)
        for (size_t i = 0; i < m; ++i) {
            const Complex w = twiddles[m + i];
            Complex* x0 = x.data() + 2 * i * k;
            Complex* x1 = x0 + k;
            for (size_t j = 0; j < k; ++j) {
                const Complex t = x0[j], u = x1[j] * w;
                x0[j] = t + u;
                x1[j] = t - u;
            }
        }
}

void ifft_dif(MyVector<Complex>& x, const MyVector<Complex>& twiddles, size_t N, double scale) {
    for (size_t m = N >> 1, k = 1; m > 0; m >>= 1, k <<= 1)
        for (size_t i = 0; i < m; ++i) {
            const Complex w = twiddles[m + i];
            Complex* x0 = x.data() + 2 * i * k;
            Complex* x1 = x0 + k;
            for (size_t j = 0; j < k; ++j) {
                const Complex u = x0[j], v = x1[j];
                x0[j] = u + v;
                x1[j] = (u - v) * w;
            }
        }
    const double scale_inv_n = scale / static_cast<double>(N);
    for (size_t i = 0; i < N; ++i) x[i] *= scale_inv_n;
}

GLRaderFFTPlan generate_rader_fft_plan(size_t p) {
    GLRaderFFTPlan plan{.p = p};
    std::tie(plan.generator_powers, plan.inverse_generator_powers) = rader_generator_powers(p);
    plan.primitive_root_powers.emplace_back(1.0, 0.0);
    for (size_t t = 1; t < p; ++t) {
        const double angle = 2.0 * std::numbers::pi * static_cast<double>(t) / static_cast<double>(p);
        plan.primitive_root_powers.emplace_back(std::cos(angle), std::sin(angle));
    }
    const size_t length = rader_convolution_length(p - 1);
    plan.convolution_twiddle_fft = fft_twiddles(length, false);
    plan.convolution_twiddle_ifft = fft_twiddles(length, true);
    for (auto* kernel : {&plan.forward_kernel_fft, &plan.inverse_kernel_fft}) {
        kernel->assign(length, Complex(0.0, 0.0));
        for (size_t i = 0; i + 1 < p; ++i) {
            const Complex root = plan.primitive_root_powers[plan.inverse_generator_powers[i]];
            (*kernel)[i] = kernel == &plan.inverse_kernel_fft ? std::conj(root) : root;
        }
        fft_dit(*kernel, plan.convolution_twiddle_fft, length);
    }
    return plan;
}

void rader_fft_line(Complex* values, const GLRaderFFTPlan& plan, bool inverse) {
    const size_t p = plan.p, phi = p - 1, length = plan.convolution_twiddle_fft.size();
    thread_local MyVector<Complex> full, convolution;
    full.resize(p);
    convolution.resize(length);
    if (inverse) {
        for (size_t ell = 0; ell < phi; ++ell) full[plan.generator_powers[ell]] = values[ell];
        Complex at_one{};
        for (size_t t = 1; t < p; ++t) at_one -= full[t] * plan.primitive_root_powers[t];
        full[0] = at_one;
    } else {
        for (size_t r = 0; r < phi; ++r) full[r] = values[r];
        full[phi] = Complex{};
    }
    for (size_t i = 0; i < length; ++i) convolution[i] = i < phi ? full[plan.generator_powers[i]] : Complex{};
    fft_dit(convolution, plan.convolution_twiddle_fft, length);
    const auto& kernel = inverse ? plan.inverse_kernel_fft : plan.forward_kernel_fft;
    for (size_t i = 0; i < length; ++i) convolution[i] *= kernel[i];
    ifft_dif(convolution, plan.convolution_twiddle_ifft, length, 1.0);
    Complex sum{};
    for (size_t t = 0; t < p; ++t) sum += full[t];
    const Complex base = full[0];
    for (size_t i = 0; i < phi; ++i) {
        Complex cyclic = convolution[i];
        if (i + phi < length) cyclic += convolution[i + phi];
        full[plan.inverse_generator_powers[i]] = base + cyclic;
    }
    full[0] = sum;
    if (inverse) {
        const double inv_p = 1.0 / static_cast<double>(p);
        for (size_t r = 0; r < phi; ++r) (values[r] = full[r]) *= inv_p;
    } else {
        for (size_t ell = 0; ell < phi; ++ell) values[ell] = full[plan.generator_powers[ell]];
    }
}
