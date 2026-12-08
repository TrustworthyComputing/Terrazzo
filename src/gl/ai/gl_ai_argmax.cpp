#include "gl/ai/gl_ai_argmax.hpp"

#include "gl/ai/gl_ai_layernorm.hpp"
#include "gl/ai/gl_ai_linear.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>

namespace {

double value(const GLPolynomial& p, double x) {
    const double t = (2.0 * x - p.lo - p.hi) / (p.hi - p.lo);
    double b1 = 0.0, b2 = 0.0;
    for (size_t k = p.chebyshev.size(); k-- > 1;) {
        const double b = 2.0 * t * b1 - b2 + p.chebyshev[k];
        b2 = b1;
        b1 = b;
    }
    return t * b1 - b2 + p.chebyshev[0];
}

// dep(d) and mult(d) of odd series (Table 1 of ePrint 2020/834).
struct Degree {
    size_t degree, relins;
};
constexpr std::array<Degree, 31> kDegrees{{
    {3, 2},    {5, 3},    {7, 4},    {11, 5},   {13, 6},   {15, 7},   {19, 7},   {27, 8},   {29, 9},
    {31, 10},  {39, 10},  {55, 11},  {59, 12},  {61, 13},  {63, 14},  {71, 13},  {87, 14},  {103, 15},
    {119, 16}, {123, 17}, {125, 18}, {127, 19}, {135, 18}, {151, 19}, {175, 20}, {207, 21}, {239, 22},
    {247, 23}, {251, 24}, {253, 25}, {255, 26},
}};
size_t depth_of(size_t degree) { return std::bit_width(degree); }

template <class F>
void for_grid(double gap, size_t uniform, size_t chebyshev, F&& f) {
    for (size_t i = 0; uniform && i <= uniform; ++i) f(gap + (1.0 - gap) * double(i) / double(uniform));
    for (size_t i = 0; i <= chebyshev; ++i)
        f(std::sqrt(0.5 * (1.0 + gap * gap) - 0.5 * (1.0 - gap * gap) * std::cos(M_PI * double(i) / double(chebyshev))));
}

// Odd sign fit on [gap, 1]: t g(t^2), g the relative minimax fit of u^(-1/2) on [gap^2, 1].
std::pair<GLPolynomial, double> minimax_func(size_t degree, double gap, bool dense) {
    const GLPolynomial g =
        gl_minimax_fit([](double u) { return 1.0 / std::sqrt(u); }, gap * gap, 1.0, (degree + 1) / 2, false, true);
    GLPolynomial p = gl_chebyshev_fit([&](double t) { return t * value(g, t * t); }, -1.0, 1.0, degree + 1);
    for (size_t k = 0; k <= degree; k += 2) p.chebyshev[k] = 0.0;
    double error = 0.0;
    for_grid(gap, dense ? 1 << 18 : 0, dense ? 1 << 16 : 16 * degree,
             [&](double t) { error = std::max(error, std::abs(value(p, t) - 1.0)); });
    return {std::move(p), error};
}

struct MinErr {
    std::vector<double> s, e;
    double inverse(double x) const {
        const double l = std::log(x);
        if (e.empty() || l < e.front()) return 0.0;
        const size_t j = size_t(std::upper_bound(e.begin(), e.end(), l) - e.begin());
        const double s_x = j == e.size() ? s.back() : s[j - 1] + (l - e[j - 1]) / (e[j] - e[j - 1]) * (s[j] - s[j - 1]);
        return 1.0 / (1.0 + std::exp(-s_x));
    }
};
const std::vector<MinErr>& min_err() {
    static const std::vector<MinErr> tables = [] {
        constexpr size_t kPoints = 65;
        const double s0 = std::log(0x1p-24 / (1.0 - 0x1p-24)), s1 = std::log((1.0 - 0x1p-13) / 0x1p-13);
        const auto s = [&](size_t j) { return s0 + (s1 - s0) * double(j) / double(kPoints - 1); };
        std::vector<double> error(kDegrees.size() * kPoints);
#pragma omp parallel for schedule(dynamic)
        for (size_t k = 0; k < error.size(); ++k) {
            const double tau = 1.0 / (1.0 + std::exp(-s(k % kPoints)));
            try {
                error[k] = minimax_func(kDegrees[k / kPoints].degree, (1.0 - tau) / (1.0 + tau), false).second;
            } catch (const std::exception&) {
            }
        }
        std::vector<MinErr> tables(kDegrees.size());
        for (size_t k = 0; k < error.size(); ++k) {
            MinErr& t = tables[k / kPoints];
            if (error[k] >= 0x1p-36 && (t.e.empty() || std::log(error[k]) > t.e.back()))
                t.s.push_back(s(k % kPoints)), t.e.push_back(std::log(error[k]));
        }
        return tables;
    }();
    return tables;
}

// Stage 1: minimax sign fit on [gap, 1]; stage i + 1 on [1 - tau_i, 1 + tau_i].
GLMinimaxComp minimax_comp(const std::vector<size_t>& chain, double gap, double margin) {
    GLMinimaxComp c;
    double tau = 0.0, g = gap;
    for (const size_t i : chain) {
        if (!c.stages.empty()) {
            for (double& v : c.stages.back().chebyshev) v /= 1.0 + tau;
            g = (1.0 - tau) / (1.0 + tau);
        }
        auto [p, error] = minimax_func(kDegrees[i].degree, g, true);
        for (size_t j = 0; j <= (1 << 14); ++j)
            if (std::abs(value(p, g * double(j) / (1 << 14))) > 1.0 + error) return {};
        if (!((tau = error + margin) < 1.0)) return {};
        c.stages.push_back(std::move(p));
        c.depth += depth_of(kDegrees[i].degree);
    }
    for (double& v : c.stages.back().chebyshev) v *= 0.5;
    c.bound = 0.5 * tau;
    return c;
}

}  // namespace

GLMinimaxComp gl_minimax_comp(double alpha, double gap, size_t depth, double margin) {
    if (!(alpha > 0.0) || !(gap > 0.0 && gap < 1.0) || !(margin >= 0.0))
        throw std::invalid_argument("gl_minimax_comp: alpha is positive, the gap in (0, 1), the margin not negative");
    // DP over at most four stages: h(k, m, n) is the largest tau k stages, m relins and n levels bring within 2^(1 -
    // alpha).
    constexpr size_t kStages = 4, kMaxRelins = 128;
    const std::vector<MinErr>& tables = min_err();
    const size_t width = depth + 1, plane = (kMaxRelins + 1) * width;
    std::vector<double> h(kStages * plane, std::exp2(1.0 - alpha));
    std::vector<size_t> first(h.size(), kDegrees.size());
    for (size_t k = 1; k < kStages; ++k)
        for (size_t m = 0; m <= kMaxRelins; ++m)
            for (size_t n = 0; n < width; ++n) {
                double& best = h[k * plane + m * width + n];
                best = h[(k - 1) * plane + m * width + n];
                for (size_t i = 0; i < kDegrees.size(); ++i) {
                    const size_t p = kDegrees[i].relins, d = depth_of(kDegrees[i].degree);
                    if (p > m || d > n) continue;
                    const double rest = h[(k - 1) * plane + (m - p) * width + n - d] - margin;
                    const double tau = rest > 0.0 ? tables[i].inverse(rest) : 0.0;
                    if (tau > best) best = tau, first[k * plane + m * width + n] = i;
                }
            }
    std::vector<double> first_error(kDegrees.size(), 2.0);
#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < kDegrees.size(); ++i) try {
            if (depth_of(kDegrees[i].degree) <= depth) first_error[i] = minimax_func(kDegrees[i].degree, gap, false).second;
        } catch (const std::exception&) {
        }
    std::set<std::vector<size_t>> tried;
    for (size_t m = 0; m <= kMaxRelins; ++m)
        for (size_t i = 0; i < kDegrees.size(); ++i) {
            const size_t p = kDegrees[i].relins, d = depth_of(kDegrees[i].degree);
            if (p > m || d > depth || first_error[i] + margin > h[(kStages - 1) * plane + (m - p) * width + depth - d])
                continue;
            std::vector<size_t> chain{i};
            for (size_t k = kStages - 1, r = m - p, n = depth - d; k > 0; --k)
                if (const size_t j = first[k * plane + r * width + n]; j < kDegrees.size()) {
                    chain.push_back(j);
                    r -= kDegrees[j].relins;
                    n -= depth_of(kDegrees[j].degree);
                }
            if (!tried.insert(chain).second) continue;
            GLMinimaxComp c = minimax_comp(chain, gap, margin);
            if (!c.stages.empty() && c.bound <= std::exp2(-alpha)) return c;
        }
    return {};
}

namespace {

void eval_minimax_comp(GLContext& ctx, GLSliceCiphertext& x, const GLMinimaxComp& comp) {
    for (const GLPolynomial& p : comp.stages) {
        if (x.level() < depth_of(p.chebyshev.size() - 1))
            gl_bootstrap_inplace(ctx, x, {.kind = GLBootstrapKind::EvalModReal});
        gl_eval_poly_inplace(ctx, x, p, /*input_normalized=*/true);
    }
    gl_add_const_inplace(ctx, x, 0.5);
}

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("gl_argmax: " + message); }

// x -> 3x^2 - 2x^3 (error e -> 3e^2 + 2e^3).
size_t precleaning(double e, double room) {
    size_t steps = 0;
    for (; e > room; ++steps) {
        if (e >= 0.25) fail("the comparison's error is too large to clean");
        e = e * e * (3.0 + 2.0 * e);
    }
    return steps;
}
double uncleaned(double e, size_t steps) {
    for (; steps; --steps) {
        double lo = 0.0, hi = 0.25;
        for (int i = 0; i < 64; ++i) {
            const double x = 0.5 * (lo + hi);
            (x * x * (3.0 + 2.0 * x) > e ? hi : lo) = x;
        }
        e = lo;
    }
    return e;
}

void clean_step(GLContext& ctx, GLSliceCiphertext& x) {
    GLSliceCiphertext w = gl_clone(ctx, x);
    gl_mul_const_inplace(ctx, w, -2.0);
    gl_add_const_inplace(ctx, w, 3.0);
    gl_square_inplace(ctx, x);
    gl_mul_inplace(ctx, x, w);
}

}  // namespace

void gl_argmax_requirements(GLRequirements& req, const GLArgmaxParams& params) {
    gl_push_unique(req.bootstrap_intervals, GLInterval{-params.bound, params.bound, true});
    gl_push_unique(req.bootstrap_intervals, GLInterval{params.bit_interval.lo, params.bit_interval.hi});
    req.slice_bootstrap = req.public_key = true;
}

GLArgmax gl_prepare_sign(GLContext& ctx, const GLArgmaxParams& params, size_t rows) {
    if (!(params.bound > 0.0) || !(params.gap > 0.0 && params.gap < 1.0)) fail("the bound is positive, the gap in (0, 1)");
    if (!(params.bit_interval.lo < 0.0 && params.bit_interval.hi > 1.0)) fail("the bit interval contains [0, 1]");
    GLArgmax a{.params = params};
    const size_t top = ctx.schedule().application_top;
    const double room = std::expm1(std::log1p(params.clean_input_bound - params.refresh_error));
    for (const int mode : {0, 1, 2})
        for (size_t steps = 0; a.step.stages.empty() && 2 * steps + 1 + (mode ? 0 : 2) <= top; ++steps) {
            const bool mid = mode > 0;
            const double e = uncleaned(room, steps) - (mid ? params.refresh_error : 0.0);
            a.mid_refresh = mid;
            if (2.0 * e > params.refresh_error)
                a.step = gl_minimax_comp(-std::log2(e), params.gap, mode == 2 ? 32 : mid ? top : top - 2 * steps - 1,
                                         (mode == 2 ? 2.0 : 1.0) * params.refresh_error);
        }
    if (a.step.stages.empty()) fail("no comparison within the application top's levels: widen the gap");
    if (a.step.bound >= std::min(-params.bit_interval.lo, params.bit_interval.hi - 1.0))
        fail("the bit interval does not hold the comparison's outputs");
    a.preclean_steps = precleaning(a.step.bound + (a.mid_refresh ? params.refresh_error : 0.0), room);
    const size_t start = a.mid_refresh ? top : top - a.step.depth;
    if (2 * a.preclean_steps + 1 > start) fail("the cleaning steps take more levels than a refresh gives");
    if (rows < ctx.params().getN())
        a.output_mask.emplace(
            gl_column_plaintext(ctx, [&](size_t x, size_t) { return x < rows ? 1.0 : 0.0; }, start - 2 * a.preclean_steps));
    return a;
}

std::pair<GLSliceCiphertext, double> gl_private_argmax(GLContext& ctx, const GLSliceCiphertext& input,
                                                       const GLArgmax& a, const GLArgmaxObserver& observe) {
    const auto stage = [&](const char* name, const GLSliceCiphertext& x) {
        if (observe) observe(name, x);
    };
    const GLArgmaxParams& p = a.params;
    const GLBootstrapRequest bits{.kind = GLBootstrapKind::EvalModReal, .interval = p.bit_interval};
    GLSliceCiphertext y = gl_clone(ctx, input);
    gl_bootstrap_inplace(ctx, y, {.kind = GLBootstrapKind::EvalModReal, .interval = {-p.bound, p.bound, true}});
    stage("differences", y);
    eval_minimax_comp(ctx, y, a.step);
    stage("step", y);
    if (a.mid_refresh) {
        gl_bootstrap_inplace(ctx, y, bits);
        stage("bit refresh", y);
    }
    for (size_t k = 0; k < a.preclean_steps; ++k) clean_step(ctx, y);
    if (a.preclean_steps) stage("pre-cleaning", y);
    if (a.output_mask) gl_mul_plain_inplace(ctx, y, *a.output_mask);
    stage("products and mask", y);
    gl_bootstrap_inplace(ctx, y, bits);
    stage("bit bootstrap", y);
    const double bound = gl_clean_inplace(ctx, y, p.clean_input_bound, p.sd_bits);
    stage("cleaning", y);
    gl_sanitize_inplace(ctx, y, bound, p.sd_bits);
    stage("sanitization", y);
    return {std::move(y), bound};
}

namespace {

size_t rounds_of(size_t slices, size_t steps) { return size_t(std::bit_width(slices) - 1) + steps; }

void rotate(GLContext& ctx, GLSliceCiphertext& x, const std::pair<int64_t, int64_t>& step) {
    if (step.first) gl_rotate_x_inplace(ctx, x, step.first);
    if (step.second) gl_rotate_w_inplace(ctx, x, step.second);
}

// Each slice made exactly real (x + conj x) so no imaginary noise moves into its partner.
GLBootstrapRequest doubled(GLBootstrapRequest r) {
    r.interval.lo *= 2, r.interval.hi *= 2;
    return r;
}
void refresh_real(GLContext& ctx, std::span<GLSliceCiphertext* const> xs, const GLBootstrapRequest& r) {
    for (GLSliceCiphertext* x : xs) {
        GLSliceCiphertext c = gl_clone(ctx, *x);
        gl_conjugate_inplace(ctx, c);
        gl_add_inplace(ctx, *x, c);
    }
    for (size_t i = 0; i < xs.size(); i += 2)
        if (i + 1 < xs.size()) gl_bootstrap_pair_inplace(ctx, *xs[i], *xs[i + 1], doubled(r));
        else gl_bootstrap_inplace(ctx, *xs[i], doubled(r));
    if (!r.interval.normalize)
        for (GLSliceCiphertext* x : xs) gl_mul_const_inplace(ctx, *x, 0.5);
}

}  // namespace

void gl_tournament_requirements(GLRequirements& req, const GLArgmaxParams& params,
                                std::span<const std::pair<int64_t, int64_t>> steps, size_t level) {
    gl_argmax_requirements(req, params);
    gl_push_unique(req.bootstrap_intervals, GLInterval{-2 * params.bound, 2 * params.bound, true});
    gl_push_unique(req.bootstrap_intervals, GLInterval{-params.bound, params.bound});
    gl_push_unique(req.bootstrap_intervals, GLInterval{2 * params.bit_interval.lo, 2 * params.bit_interval.hi});
    for (const auto& [x, w] : steps) {
        if (x) gl_require_rotation(req.x_rotations, req.x_rotation_levels, x, level);
        if (w) gl_require_rotation(req.w_rotations, req.w_rotation_levels, w, level);
    }
}

GLArgmax gl_prepare_tournament(GLContext& ctx, const GLArgmaxParams& params, size_t slices,
                               std::vector<std::pair<int64_t, int64_t>> steps, size_t outputs, size_t level) {
    if (!std::has_single_bit(slices)) fail("the tournament takes a power of two of slices");
    const size_t n = ctx.params().getN();
    if (rounds_of(slices, steps.size()) > n) fail("more rounds than rows");
    for (int64_t r = 1; r < int64_t(rounds_of(slices, steps.size())); r *= 2)
        if (std::find(steps.begin(), steps.end(), std::pair<int64_t, int64_t>{r, 0}) == steps.end())
            fail("the packing needs the X step " + std::to_string(r));
    GLArgmax t = gl_prepare_sign(ctx, params, n);
    t.slices = slices, t.level = level, t.steps = std::move(steps);
    if (!t.mid_refresh || 2 * t.preclean_steps + 1 + 3 > ctx.schedule().application_top)
        fail("a round's bit needs the halved refresh, the cleaning and three levels");
    t.winners.emplace(gl_column_plaintext(ctx, [&](size_t x, size_t w) { return x == 0 && w < outputs ? 1.0 : 0.0; }, 1));
    return t;
}

std::pair<GLSliceCiphertext, double> gl_private_tournament(GLContext& ctx, std::vector<GLSliceCiphertext> m,
                                                           const GLArgmax& t, const GLArgmaxObserver& observe,
                                                           std::optional<GLSliceCiphertext>* refreshed) {
    if (m.size() != t.slices) fail("the scores are not the prepared slices");
    const GLArgmaxParams& p = t.params;
    const GLBootstrapRequest values_refresh{.kind = GLBootstrapKind::EvalModReal, .interval = {-p.bound / 2, p.bound / 2}};
    const GLBootstrapRequest bits{.kind = GLBootstrapKind::EvalModReal, .interval = p.bit_interval};
    const GLBootstrapRequest differences{.kind = GLBootstrapKind::EvalModReal, .interval = {-p.bound, p.bound, true}};
    const auto rotated = [&](const GLSliceCiphertext& x, const std::pair<int64_t, int64_t>& step) {
        GLSliceCiphertext y = gl_clone(ctx, x);
        if (y.level() > t.level) gl_modswitch_inplace(ctx, y, t.level);
        rotate(ctx, y, step);
        return y;
    };
    // planes[0] holds the scores, planes[i > 0] round i's bits; a round moves each kept e to l where its bit c is 1:
    // e += c (l - e).
    std::vector<std::vector<GLSliceCiphertext>> planes;
    planes.push_back(std::move(m));
    const auto lift = [&](std::vector<GLSliceCiphertext*> xs, const GLBootstrapRequest& r) {
        std::erase_if(xs, [](const GLSliceCiphertext* x) { return x->level() >= 1; });
        refresh_real(ctx, xs, r);
    };
    const auto round = [&](std::vector<std::vector<GLSliceCiphertext*>> es,
                           std::vector<std::vector<GLSliceCiphertext>> ls) {
        std::vector<GLSliceCiphertext*> values = es[0], bit_slices;
        for (GLSliceCiphertext& l : ls[0]) values.push_back(&l);
        for (size_t i = 1; i < es.size(); ++i) {
            bit_slices.insert(bit_slices.end(), es[i].begin(), es[i].end());
            for (GLSliceCiphertext& l : ls[i]) bit_slices.push_back(&l);
        }
        lift(values, values_refresh);
        lift(bit_slices, bits);
        std::vector<GLSliceCiphertext> c;
        std::vector<GLSliceCiphertext*> cs;
        for (size_t j = 0; j < es[0].size(); ++j) {
            c.push_back(gl_clone(ctx, ls[0][j]));
            gl_sub_inplace(ctx, c.back(), *es[0][j]);
        }
        for (GLSliceCiphertext& x : c) cs.push_back(&x);
        refresh_real(ctx, cs, differences);
        for (GLSliceCiphertext& x : c) eval_minimax_comp(ctx, x, t.step);
        refresh_real(ctx, cs, bits);
        for (GLSliceCiphertext& x : c)
            for (size_t k = 0; k <= t.preclean_steps; ++k) clean_step(ctx, x);
        for (size_t j = 0; j < c.size(); ++j)
            for (size_t i = 0; i < es.size(); ++i) {
                gl_sub_inplace(ctx, ls[i][j], *es[i][j]);
                gl_mul_inplace(ctx, ls[i][j], c[j]);
                gl_add_inplace(ctx, *es[i][j], ls[i][j]);
            }
        return c;
    };
    for (size_t half = t.slices / 2; half; half /= 2) {
        std::vector<std::vector<GLSliceCiphertext*>> es(planes.size());
        std::vector<std::vector<GLSliceCiphertext>> ls(planes.size());
        for (size_t i = 0; i < planes.size(); ++i)
            for (size_t e = 0; e < half; ++e) {
                es[i].push_back(&planes[i][e]);
                ls[i].push_back(std::move(planes[i][e + half]));
            }
        std::vector<GLSliceCiphertext> next = round(std::move(es), std::move(ls));
        for (auto& plane : planes) plane.erase(plane.begin() + std::ptrdiff_t(half), plane.end());
        planes.push_back(std::move(next));
        if (observe) observe("slice round", planes[0].front());
    }
    for (const auto& step : t.steps) {
        std::vector<GLSliceCiphertext*> heads;
        for (auto& plane : planes) heads.push_back(&plane[0]);
        lift({heads[0]}, values_refresh);
        lift(std::vector<GLSliceCiphertext*>(heads.begin() + 1, heads.end()), bits);
        std::vector<std::vector<GLSliceCiphertext*>> es;
        std::vector<std::vector<GLSliceCiphertext>> ls(planes.size());
        for (size_t i = 0; i < planes.size(); ++i) {
            es.push_back({heads[i]});
            ls[i].push_back(rotated(planes[i][0], step));
        }
        std::vector<GLSliceCiphertext> c = round(std::move(es), std::move(ls));
        planes.emplace_back().push_back(std::move(c.front()));
        if (observe) observe("rotation round", planes[0].front());
    }
    std::vector<GLSliceCiphertext*> winners;
    for (size_t i = 1; i < planes.size(); ++i) winners.push_back(&planes[i][0]);
    lift(winners, bits);
    std::vector<GLSliceCiphertext> packed;
    for (GLSliceCiphertext* x : winners) {
        if (x->level() > 1) gl_modswitch_inplace(ctx, *x, 1);
        gl_mul_plain_inplace(ctx, *x, *t.winners);
        packed.push_back(std::move(*x));
    }
    GLSliceCiphertext y = gl_pack_rows(ctx, std::move(packed));
    if (observe) observe("packed bits", y);
    gl_bootstrap_inplace(ctx, y, bits);
    if (observe) observe("bit bootstrap", y);
    clean_step(ctx, y);
    gl_bootstrap_inplace(ctx, y, bits);
    if (refreshed) {
        refreshed->emplace(gl_clone(ctx, y));
        for (int step = 0; step < 3; ++step) clean_step(ctx, **refreshed);
    }
    const double e = p.clean_input_bound;
    const double bound = gl_clean_inplace(ctx, y, e * e * (3.0 + 2.0 * e) + 0x1p-30 + p.refresh_error, p.sd_bits);
    if (observe) observe("cleaning", y);
    gl_sanitize_inplace(ctx, y, bound, p.sd_bits);
    if (observe) observe("sanitization", y);
    return {std::move(y), bound};
}
