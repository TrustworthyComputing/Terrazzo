#include "front/gl_cuda_backend.hpp"
#include "gl/encoding/gl_encoding.hpp"
#include "operations/arith/gl_device_clean.hpp"
#include "operations/bootstrap/gl_device_evalmod_bootstrap_api.hpp"

#include <bit>
#include <chrono>
#include <type_traits>

namespace {

// A bootstrap output this close to its level's table scale snaps onto it.
constexpr long double kScaleSnap = 1e-6L;

template <class Ct>
void bootstrap(GLContext& ctx, Ct& ct, const GLBootstrapRequest& request, Ct* pair = nullptr) {
    std::vector<Ct*> cts{&ct};
    if (pair) cts.push_back(pair);
    for (Ct* c : cts) require_table_scale(ctx, *c, "gl_bootstrap_inplace");
    if (pair && request.kind != GLBootstrapKind::EvalModReal)
        fail("gl_bootstrap_pair_inplace: the pair holds real messages (EvalModReal)");
    if (request.level && (*request.level == 0 || *request.level > ctx.schedule().application_top))
        fail("gl_bootstrap_inplace: the output level must lie in [1, the application top]");
    const auto [lo, hi, normalize] = request.interval;
    if (!(std::isfinite(lo) && std::isfinite(hi) && lo < hi))
        fail("gl_bootstrap_inplace: the interval needs finite lo < hi");
    const double center = 0.5 * (lo + hi), radius = 0.5 * (hi - lo);
    if (center != 0.0)
        for (Ct* c : cts) gl_add_const_inplace(ctx, *c, -center);
    // ScaleDown maps [-B, B] onto q0 / message ratio with one integer; a larger bound first takes an exact 2^-k on a
    // spare level.
    double bound = radius;
    int shrink = 0;
    const auto& m = cuda_gl::gl_device_bootstrap_material(ctx.impl().ctx_);
    const double headroom = 0.5 * static_cast<double>(m.q_entry / static_cast<long double>(ctx.params().getScale()) /
                                                      m.message_ratio);
    if (bound > headroom) {
        shrink = static_cast<int>(std::ceil(std::log2(bound / headroom)));
        for (Ct* c : cts) {
            if (c->level() == 0)
                fail("gl_bootstrap_inplace: the bound " + std::to_string(radius) +
                     " exceeds the bootstrap headroom " + std::to_string(headroom) +
                     "; the input needs a level above 0");
            ctx.impl().mul_const(device(*c), std::ldexp(1.0, -shrink));
        }
        bound = std::ldexp(bound, -shrink);
    }
    GLBackend& b = ctx.impl();
    size_t output_level = 0;
    if (request.level)
        for (const size_t prepared : b.ctx_.desc().bootstrap_output_levels)
            if (prepared >= ctx.schedule().physical(*request.level) && (!output_level || prepared < output_level))
                output_level = prepared;
    constexpr bool slice = std::is_same_v<Ct, GLSliceCiphertext>;
    if (pair && (slice || device(ct).message_state == GLMessageEncodingState::xw())) {
        GLDeviceCiphertext &re = device(ct), &im = device(*pair);
        for (GLDeviceCiphertext* c : {&re, &im}) {
            b.prepare_bootstrap(*c);
            b.to_domain(*c, GLDomain::EvalXW);
        }
        b.same_label(re, im);
        cuda_gl::gl_device_mul_i_inplace(b.ctx_, im);
        cuda_gl::gl_device_add_inplace(b.ctx_, re, im);
        im = GLDeviceCiphertext{};
        cuda_gl::gl_device_evalmod_bootstrap(b.ctx_, re, {.bound = bound, .xw = true, .slice = slice,
            .normalized = normalize, .imag = &im, .output_level = output_level});
    } else {
        // An xyw message is Mod1'd through its Y DFT, so it takes the complex bootstrap.
        for (Ct* c : cts) {
            GLDeviceCiphertext& d = device(*c);
            b.prepare_bootstrap(d);
            const bool xw = slice || !(d.message_state == GLMessageEncodingState::xyw());
            if (!slice) b.to_domain(d, xw ? GLDomain::EvalXW : GLDomain::EvalXYW);
            cuda_gl::gl_device_evalmod_bootstrap(b.ctx_, d, {.bound = bound, .xw = xw, .slice = slice,
                .normalized = normalize, .real = xw && request.kind == GLBootstrapKind::EvalModReal,
                .output_level = output_level});
        }
    }
    for (Ct* c : cts) {
        const long double table = ctx.schedule().at(c->level()).scale;
        if (std::abs(c->scale() / table - 1.0L) > kScaleSnap)
            fail("gl_bootstrap_inplace: the bootstrap output is off its level's scale (level " +
                 std::to_string(c->level()) + ", scale 2^" + std::to_string(double(std::log2(c->scale()))) +
                 ", table 2^" + std::to_string(double(std::log2(table))) + ")");
        device(*c).relabel(table);
        if (shrink != 0 && !normalize) ctx.impl().mul_integer(device(*c), uint64_t{1} << shrink);
        if (center != 0.0 && !normalize) gl_add_const_inplace(ctx, *c, center);
        if (request.level && c->level() < *request.level)
            fail("gl_bootstrap_inplace: the bootstrap landed below the requested level");
        if (request.level && c->level() > *request.level) gl_modswitch_inplace(ctx, *c, *request.level);
    }
}

}  // namespace

template <class Ct>
void timed_bootstrap(GLContext& ctx, Ct& ct, const GLBootstrapRequest& request, Ct* pair = nullptr) {
    if (!ctx.bootstrap_ms) return bootstrap(ctx, ct, request, pair);
    gl_synchronize(ctx);
    const auto start = std::chrono::steady_clock::now();
    bootstrap(ctx, ct, request, pair);
    gl_synchronize(ctx);
    *ctx.bootstrap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void gl_bootstrap_inplace(GLContext& ctx, GLCiphertext& ct, const GLBootstrapRequest& request) {
    timed_bootstrap(ctx, ct, request);
}

void gl_bootstrap_inplace(GLContext& ctx, GLSliceCiphertext& slice, const GLBootstrapRequest& request) {
    timed_bootstrap(ctx, slice, request);
}

void gl_bootstrap_pair_inplace(GLContext& ctx, GLCiphertext& a, GLCiphertext& b, const GLBootstrapRequest& request) {
    timed_bootstrap(ctx, a, request, &b);
}

void gl_bootstrap_pair_inplace(GLContext& ctx, GLSliceCiphertext& a, GLSliceCiphertext& b,
                               const GLBootstrapRequest& request) {
    timed_bootstrap(ctx, a, request, &b);
}

namespace {

// T_{2k} = 2 T_k^2 - 1, T_{a+b} = 2 T_a T_b - T_{b-a}: ceil(log2 d) levels, one more for the coefficients.
void eval_poly_full(GLContext& ctx, GLCiphertext& ct, const std::vector<double>& coeffs) {
    const size_t degree = coeffs.size() - 1;
    std::vector<std::optional<GLCiphertext>> t(degree + 1);
    t[1].emplace(ctx.impl().clone(ct));
    std::optional<GLCiphertext> aligned_t1;
    for (size_t k = 2; k <= degree; ++k) {
        const size_t a = k / 2, b = k - a;
        GLCiphertext product = ctx.impl().clone(*t[a]);
        if (a == b) {
            gl_square_inplace(ctx, product);
        } else {
            gl_mul_inplace(ctx, product, *t[b], /*consume_rhs=*/false);
        }
        gl_mul_integer_inplace(ctx, product, 2);
        if (a == b) {
            gl_add_const_inplace(ctx, product, -1.0);
        } else {
            if (!aligned_t1 || aligned_t1->level() != product.level()) {
                // Derived from the original: staged modswitches round differently than a direct level change.
                aligned_t1.emplace(ctx.impl().clone(*t[1]));
                gl_modswitch_inplace(ctx, *aligned_t1, product.level());
            }
            gl_sub_inplace(ctx, product, *aligned_t1);
        }
        t[k].emplace(std::move(product));
    }
    aligned_t1.reset();
    std::optional<GLCiphertext> sum;
    for (size_t k = degree; k >= 1; --k) {
        if (coeffs[k] == 0.0) {
            t[k].reset();
            continue;
        }
        GLCiphertext term = std::move(*t[k]);
        t[k].reset();
        gl_mul_const_inplace(ctx, term, sum ? std::abs(coeffs[k]) : coeffs[k]);
        if (!sum) {
            sum.emplace(std::move(term));
        } else {
            align_levels_mutable(ctx, *sum, term);
            if (coeffs[k] < 0.0) gl_sub_inplace(ctx, *sum, term);
            else gl_add_inplace(ctx, *sum, term);
        }
    }
    if (coeffs[0] != 0.0) gl_add_const_inplace(ctx, *sum, coeffs[0]);
    ct = std::move(*sum);
}

template <class Ct>
void eval_poly(GLContext& ctx, Ct& ct, const GLPolynomial& poly, bool input_normalized, bool xw,
               bool parts = false, std::optional<GLCiphertext>* conjugate = nullptr) {
    require_table_scale(ctx, ct, "gl_eval_poly_inplace");
    std::vector<double> coeffs = poly.chebyshev;
    while (coeffs.size() > 1 && coeffs.back() == 0.0) coeffs.pop_back();
    if (coeffs.size() < 2) fail("gl_eval_poly_inplace: the polynomial needs degree >= 1");
    for (double c : coeffs)
        if (!std::isfinite(c)) fail("gl_eval_poly_inplace: non-finite coefficient");
    if (!(std::isfinite(poly.lo) && std::isfinite(poly.hi) && poly.lo < poly.hi))
        fail("gl_eval_poly_inplace: the interval needs finite lo < hi");
    const size_t degree = coeffs.size() - 1;
    const bool map = !input_normalized && (poly.lo != -1.0 || poly.hi != 1.0);
    const size_t body = xw ? static_cast<size_t>(std::bit_width(degree))
                           : static_cast<size_t>(std::bit_width(degree - 1)) + 1;
    const size_t depth = body + (map ? 1 : 0);
    if (ct.level() < depth)
        fail("gl_eval_poly_inplace: needs " + std::to_string(depth) + " levels, the ciphertext has " +
             std::to_string(ct.level()));
    if constexpr (std::is_same_v<Ct, GLCiphertext>)
        if (parts) {
            GLDeviceCiphertext conj;
            ctx.impl().eval_poly(device(ct), coeffs, true, conjugate ? &conj : nullptr);
            if (conjugate) {
                conj.relabel(device(ct).scale);
                conjugate->emplace(ctx.impl().wrap(std::move(conj)));
            }
            return;
        }
    // An explicit affine with one rescale: relabelling the scale would carry the radius into the power basis.
    if (map) {
        ctx.impl().mul_const(device(ct), 2.0 / (poly.hi - poly.lo));
        gl_add_const_inplace(ctx, ct, -(poly.lo + poly.hi) / (poly.hi - poly.lo));
    }
    if (xw) {
        ctx.impl().eval_poly(device(ct), coeffs);
    } else if constexpr (std::is_same_v<Ct, GLCiphertext>) {
        eval_poly_full(ctx, ct, coeffs);
    }
    require_table_scale(ctx, ct, "gl_eval_poly_inplace output");
}

}  // namespace

void gl_eval_poly_inplace(GLContext& ctx, GLCiphertext& ct, const GLPolynomial& poly, bool input_normalized) {
    eval_poly(ctx, ct, poly, input_normalized, ct.state() == GLMessageEncodingState::xw());
}

void gl_eval_poly_inplace(GLContext& ctx, GLSliceCiphertext& slice, const GLPolynomial& poly, bool input_normalized) {
    eval_poly(ctx, slice, poly, input_normalized, true);
}

void gl_eval_poly_parts_inplace(GLContext& ctx, GLCiphertext& z, const GLPolynomial& poly,
                                std::optional<GLCiphertext>* conjugate) {
    require_xw(z, "gl_eval_poly_parts_inplace");
    eval_poly(ctx, z, poly, true, true, true, conjugate);
}

GLPlaintext gl_encode_column(GLContext& ctx, const MyVector<MyVector<Complex>>& columns, size_t level) {
    require_level(ctx, level, "gl_encode_column");
    if (columns.size() != ctx.params().getPhi() ||
        std::any_of(columns.begin(), columns.end(), [&](const auto& c) { return c.size() != ctx.params().getN(); }))
        fail("gl_encode_column: one column of n values per W slot");
    return wrap(ctx.impl().ctx_.encode_slice(columns, ctx.schedule().physical(level), ctx.schedule().at(level).scale),
                level, GLMessageEncodingState::xw());
}

double gl_clean_inplace(GLContext& ctx, GLSliceCiphertext& slice, double input_bound, size_t sd_bits) {
    require_table_scale(ctx, slice, "gl_clean_inplace");
    if (!(input_bound > 0.0 && input_bound < 0.25)) fail("gl_clean_inplace: the input bound must lie in (0, 1/4)");
    return cuda_gl::gl_device_clean_bits(ctx.impl().ctx_, device(slice), input_bound, ctx.schedule().physical(0), sd_bits);
}

void gl_sanitize_inplace(GLContext& ctx, GLSliceCiphertext& slice, double coefficient_bound, size_t sd_bits) {
    if (!(coefficient_bound > 0.0 && std::isfinite(coefficient_bound)))
        fail("gl_sanitize_inplace: the coefficient bound must be positive");
    GLBackend& b = ctx.impl();
    if (!b.public_key_) fail("gl_sanitize_inplace needs GLRequirements::public_key");
    cuda_gl::gl_device_sanitize(b.ctx_, device(slice), *b.public_key_, b.flood_seed_, b.flood_nonce_++, coefficient_bound,
                                sd_bits, ctx.schedule().physical(0));
}

