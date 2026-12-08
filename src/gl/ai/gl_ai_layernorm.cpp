#include "gl/ai/gl_ai_layernorm.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>

extern "C" void dgesv_(const int*, const int*, double*, const int*, int*, double*, const int*, int*);

GLPolynomial gl_chebyshev_fit(const std::function<double(double)>& f, double lo, double hi, size_t count) {
    GLPolynomial p{std::vector<double>(count), lo, hi};
    for (size_t k = 0; k < count; ++k) {
        long double sum = 0.0L;
        for (size_t node = 0; node < count; ++node) {
            const long double theta = std::numbers::pi_v<long double> * (node + 0.5L) / count;
            sum += f(0.5 * (lo + hi) + 0.5 * (hi - lo) * static_cast<double>(std::cos(theta))) * std::cos(k * theta);
        }
        p.chebyshev[k] = static_cast<double>(2.0L * sum / count);
    }
    p.chebyshev[0] *= 0.5;
    return p;
}

GLPolynomial gl_minimax_fit(const std::function<double(double)>& f, double lo, double hi, size_t count, bool even,
                            bool relative) {
    // Fitted in u on [-1, 1]: t = u, or t = sqrt((u + 1) / 2) with T_k(u) = T_2k(t).
    const size_t m = even ? (count - 1) / 2 : count - 1, n = m + 2, samples = 64 * n;
    const auto x_of = [&](double u) {
        return 0.5 * (lo + hi) + 0.5 * (hi - lo) * (even ? std::sqrt(std::max(0.0, 0.5 * (u + 1.0))) : u);
    };
    const auto basis = [&](double u, double* t) {
        t[0] = 1.0;
        for (size_t k = 1; k <= m; ++k) t[k] = k == 1 ? u : 2.0 * u * t[k - 1] - t[k - 2];
    };
    std::vector<double> ref(n), grid(samples), fg(samples), err(samples), t(m + 1), a(n * n), c(n), best;
    std::vector<int> pivots(n);
    double scale = 0.0, best_worst = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) ref[i] = -std::cos(std::numbers::pi * double(i) / double(m + 1));
    for (size_t j = 0; j < samples; ++j) {
        grid[j] = -std::cos(std::numbers::pi * double(j) / double(samples - 1));
        fg[j] = f(x_of(grid[j]));
        scale = std::max(scale, std::abs(fg[j]));
    }
    // Below this the error is rounding noise.
    const double floor = 64.0 * std::numeric_limits<double>::epsilon() * (relative ? 1.0 : scale);
    for (int iteration = 0; iteration < 60; ++iteration) {
        for (size_t i = 0; i < n; ++i) {
            c[i] = f(x_of(ref[i]));
            basis(ref[i], t.data());
            for (size_t k = 0; k <= m; ++k) a[k * n + i] = t[k];
            a[(m + 1) * n + i] = (i % 2 ? -1.0 : 1.0) * (relative ? std::abs(c[i]) : 1.0);
        }
        int order = int(n), one = 1, info = 0;
        dgesv_(&order, &one, a.data(), &order, pivots.data(), c.data(), &order, &info);
        if (info) throw std::runtime_error("gl_minimax_fit: singular Remez system");
        double worst = 0.0;
        for (size_t j = 0; j < samples; ++j) {
            basis(grid[j], t.data());
            double p = 0.0;
            for (size_t k = 0; k <= m; ++k) p += c[k] * t[k];
            err[j] = (p - fg[j]) / (relative ? std::abs(fg[j]) : 1.0);
            worst = std::max(worst, std::abs(err[j]));
        }
        if (worst >= best_worst) break;
        best.assign(c.begin(), c.begin() + long(m + 1));
        best_worst = worst;
        if (worst <= 1.001 * std::abs(c[m + 1]) || worst <= floor) break;
        std::vector<size_t> extrema;
        for (size_t j = 0; j < samples;) {
            size_t best = j;
            for (const bool sign = err[j] >= 0.0; j < samples && (err[j] >= 0.0) == sign; ++j)
                if (std::abs(err[j]) > std::abs(err[best])) best = j;
            extrema.push_back(best);
        }
        while (extrema.size() > n)
            extrema.erase(std::abs(err[extrema.front()]) < std::abs(err[extrema.back()]) ? extrema.begin()
                                                                                       : extrema.end() - 1);
        if (extrema.size() < n) break;
        for (size_t i = 0; i < n; ++i) ref[i] = grid[extrema[i]];
    }
    GLPolynomial p{std::vector<double>(count, 0.0), lo, hi};
    for (size_t k = 0; k <= m; ++k) p.chebyshev[even ? 2 * k : k] = best[k];
    return p;
}

GLInterval gl_symmetric_interval(double bound) {
    const double r = std::exp2(std::ceil(std::log2(1.125 * bound)));
    return {-r, r};
}

GLInterval GLLayerNorm::bootstrap_interval() const {
    return center ? gl_symmetric_interval(inverse_root.hi) : GLInterval{-1.125 * block_bound, 1.125 * block_bound};
}

size_t gl_polynomial_depth(const GLPolynomial& p) { return std::bit_width(p.chebyshev.size() - 1); }

size_t gl_polynomial_levels(const GLPolynomial& p) {
    return gl_polynomial_depth(p) + (p.lo != -1.0 || p.hi != 1.0 ? 1 : 0);
}

size_t GLLayerNorm::bootstrap_level(size_t input_level) const {
    return input_level + gl_polynomial_levels(inverse_root) + (newton ? 3 : 0);
}

GLLayerNorm gl_layernorm_config(size_t features, double variance_min, double variance_max, size_t degree,
                                double epsilon) {
    if (!(variance_min > 0.0 && variance_max > variance_min)) throw std::invalid_argument("gl_layernorm_config: variance range");
    // c = 1/2 keeps the input near the residual stream's size.
    const double f = static_cast<double>(features), c = 0.5;
    return {.features = features,
            .deviation_scale = c,
            .epsilon = epsilon,
            .inverse_root = gl_chebyshev_fit([=](double s) { return c / std::sqrt(s * c * c / f + epsilon); },
                                             f * variance_min / (c * c), f * variance_max / (c * c), degree + 1),
            .bootstrap_variance = true};
}

GLLayerNorm gl_rmsnorm_config(size_t features, double mean_square_min, double mean_square_max,
                              double block_square_max, size_t degree, double epsilon, bool bootstrap_variance,
                              size_t w_blocks) {
    const double max_bound = 511.998;
    if (!(mean_square_min > 0.0 && mean_square_max > mean_square_min))
        throw std::invalid_argument("gl_rmsnorm_config: mean-square range");
    if (bootstrap_variance && !(block_square_max > 0.0 && 1.125 * block_square_max <= max_bound))
        throw std::invalid_argument("gl_rmsnorm_config: a W block's sum of squares exceeds the refresh bound");
    const double f = static_cast<double>(features);
    double k = 1.0;
    while (bootstrap_variance && 1.125 * 4.0 * k * k * block_square_max <= max_bound) k *= 2.0;
    const double r = std::max(
        1.0, std::exp2(std::round(-0.25 * std::log2((mean_square_min + epsilon) * (mean_square_max + epsilon)))));
    const double kk = k * k * f;
    return {.features = features,
            .epsilon = epsilon,
            .inverse_root = gl_minimax_fit([=](double s) { return 1.0 / (r * std::sqrt(s / kk + epsilon)); },
                                           kk * mean_square_min, kk * mean_square_max, degree + 1, false, true),
            .bootstrap_variance = bootstrap_variance,
            .center = false,
            .w_blocks = w_blocks,
            .block_bound = k * k * block_square_max,
            .square_gain = size_t(k),
            .root_gain = size_t(r)};
}

void gl_sum_rows(GLContext& ctx, GLSliceCiphertext& s) {
    for (int64_t step = 1; step < int64_t(ctx.params().getN()); step *= 2) {
        GLSliceCiphertext shifted = gl_clone(ctx, s);
        gl_rotate_x_inplace(ctx, shifted, step);
        gl_add_inplace(ctx, s, shifted);
    }
}

namespace {

// y <- y (3/2 + h y^2): one Newton step for y = 1/sqrt(v), h = -v/2.
void newton_inverse_root(GLContext& ctx, GLSliceCiphertext& y, const GLSliceCiphertext& minus_half_v) {
    GLSliceCiphertext t = gl_clone(ctx, y);
    gl_square_inplace(ctx, t);
    gl_mul_inplace(ctx, t, minus_half_v);
    gl_add_const_inplace(ctx, t, 1.5);
    gl_mul_inplace(ctx, y, t);
}

GLSliceCiphertext inverse_root(GLContext& ctx, GLSliceCiphertext s, const GLLayerNorm& config, size_t input_level) {
    if (config.bootstrap_variance) {
        const GLInterval i = config.bootstrap_interval();
        const size_t level = config.bootstrap_level(input_level);
        gl_bootstrap_inplace(ctx, s, {.kind = GLBootstrapKind::EvalModReal, .interval = {i.lo, i.hi},
                                       .level = level < ctx.schedule().application_top
                                           ? std::optional<size_t>(level) : std::nullopt});
    }
    const size_t step = ctx.params().getPhi() / config.w_blocks;
    for (size_t r = config.w_blocks / 2; r >= 1; r /= 2) {
        GLSliceCiphertext turned = gl_clone(ctx, s);
        gl_rotate_w_inplace(ctx, turned, int64_t(r * step));
        gl_add_inplace(ctx, s, turned);
    }
    const double gain2 = double(config.root_gain * config.root_gain), c = config.deviation_scale;
    std::optional<GLSliceCiphertext> minus_half_v;
    if (config.newton) {
        minus_half_v.emplace(gl_clone(ctx, s));
        gl_mul_const_inplace(ctx, *minus_half_v,
                             -0.5 * gain2 / (double(config.features) * double(config.square_gain * config.square_gain)));
        gl_add_const_inplace(ctx, *minus_half_v, -0.5 * config.epsilon * gain2 / (c * c));
    }
    gl_eval_poly_inplace(ctx, s, config.inverse_root);
    if (config.newton) newton_inverse_root(ctx, s, *minus_half_v);
    return s;
}

void mul_power_of_two(GLContext& ctx, GLSliceCiphertext& z, size_t k) {
    for (; k > 1; k /= 2) {
        const GLSliceCiphertext copy = gl_clone(ctx, z);
        gl_add_inplace(ctx, z, copy);
    }
}

}  // namespace

void gl_layernorm_inplace(GLContext& ctx, GLSliceCiphertext& x, const GLLayerNorm& config) {
    const size_t n = ctx.params().getN();
    if (config.center || config.features != 2 * n * config.w_blocks || !std::has_single_bit(config.square_gain) ||
        !std::has_single_bit(config.root_gain))
        throw std::invalid_argument("gl_layernorm_inplace: a slice takes RMSNorm over its rows and W blocks");
    GLSliceCiphertext s = gl_clone(ctx, x);
    mul_power_of_two(ctx, s, config.square_gain);
    {
        GLSliceCiphertext conj = gl_clone(ctx, s);
        gl_conjugate_inplace(ctx, conj);
        gl_mul_inplace(ctx, s, conj);
    }
    gl_sum_rows(ctx, s);
    const GLSliceCiphertext y = inverse_root(ctx, std::move(s), config, x.level());
    mul_power_of_two(ctx, x, config.root_gain);
    gl_mul_inplace(ctx, x, y);
}

void gl_layernorm_inplace(GLContext& ctx, std::span<GLCiphertext> tiles, const GLLayerNorm& config) {
    const size_t n = ctx.params().getN();
    // The last tile may hold only its real half.
    const bool real_last = !tiles.empty() && config.w_blocks == 1 && config.features == n * (2 * tiles.size() - 1);
    if (tiles.empty() || (!real_last && config.features != 2 * n * tiles.size() * config.w_blocks) ||
        (config.center && config.w_blocks != 1) || !std::has_single_bit(config.w_blocks))
        throw std::invalid_argument(
            "gl_layernorm_inplace: needs fully packed tiles or a real-only last one (W blocks for RMSNorm only)");
    if (config.center) {
        GLCiphertext total = gl_clone(ctx, tiles[0]);
        for (size_t t = 1; t < tiles.size(); ++t) gl_add_inplace(ctx, total, tiles[t]);
        auto [a2, b2] = gl_split_real(ctx, total, /*doubled=*/true);
        GLSliceCiphertext mean = gl_sum_columns(ctx, a2);
        gl_add_inplace(ctx, mean, gl_sum_columns(ctx, b2));
        GLCiphertext real_mean = gl_broadcast_columns(ctx, mean);
        GLCiphertext packed_mean = gl_clone(ctx, real_mean);
        {
            GLCiphertext imag = gl_clone(ctx, real_mean);
            gl_mul_i_inplace(ctx, imag);
            gl_add_inplace(ctx, packed_mean, imag);
        }
        for (size_t t = 0; t < tiles.size(); ++t) {
            gl_mul_integer_inplace(ctx, tiles[t], 2 * config.features);
            gl_sub_inplace(ctx, tiles[t], real_last && t + 1 == tiles.size() ? real_mean : packed_mean);
        }
    }

    GLMulAccumulator squares;
    for (const GLCiphertext& tile : tiles) {
        GLCiphertext square = gl_clone(ctx, tile);
        if (config.square_gain > 1) gl_mul_integer_inplace(ctx, square, config.square_gain);
        gl_mul_accumulate(ctx, squares, square, gl_conjugate(ctx, square));
    }
    const GLSliceCiphertext y = inverse_root(ctx, gl_mul_finish_columns(ctx, std::move(squares)), config, tiles[0].level());
    for (GLCiphertext& tile : tiles) {
        if (config.root_gain > 1) gl_mul_integer_inplace(ctx, tile, config.root_gain);
        gl_mul_inplace(ctx, tile, y);
    }
}
