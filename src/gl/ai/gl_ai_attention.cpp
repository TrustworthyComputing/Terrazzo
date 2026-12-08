#include "gl/ai/gl_ai_attention.hpp"
#include "gl/ai/gl_ai_layernorm.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace {

GLInterval row_sums(const GLPolynomial& root) { return gl_symmetric_interval(root.hi); }
GLInterval root_values(const GLPolynomial& root) { return gl_symmetric_interval(1.1 / std::sqrt(root.lo)); }

template <class Ct>
void refresh(GLContext& ctx, std::span<Ct* const> cts, std::span<const GLInterval> intervals,
             std::span<const size_t> levels = {}, bool pair = true) {
    for (size_t i = 0; i < cts.size(); ++i) {
        const GLInterval& v = intervals[i];
        const bool paired = pair && i + 1 < cts.size() && intervals[i + 1] == v;
        GLBootstrapRequest request{.kind = GLBootstrapKind::EvalModReal, .interval = v};
        if (!levels.empty()) {
            const size_t level = paired ? std::max(levels[i], levels[i + 1]) : levels[i];
            if (level && level < ctx.schedule().application_top) request.level = level;
        }
        if (paired) {
            gl_bootstrap_pair_inplace(ctx, *cts[i], *cts[i + 1], request);
            ++i;
        } else {
            gl_bootstrap_inplace(ctx, *cts[i], request);
        }
    }
}

}  // namespace

std::vector<GLInterval> GLSoftmax::bootstrap_intervals() const {
    std::vector<GLInterval> out{{exponential.lo, exponential.hi, true}};
    if (output_level) out.push_back({});
    for (const auto& root : inverse_root) {
        out.push_back(row_sums(root));
        out.push_back(root_values(root));
    }
    return out;
}

std::vector<size_t> GLSoftmax::bootstrap_levels(size_t top) const {
    std::vector<size_t> out;
    size_t y = top - gl_polynomial_depth(exponential);
    for (size_t k = 0; k < inverse_root.size(); ++k) {
        const GLPolynomial& root = inverse_root[k];
        if (y < 2 + (k + 1 == inverse_root.size() ? output_level : 0)) y = top;
        size_t r = y - 1;
        if (r < gl_polynomial_levels(root)) out.push_back(r = std::min(top, y + gl_polynomial_levels(root)));
        r -= gl_polynomial_levels(root);
        if (r < y) out.push_back(r = y);
        y = std::min(y, r) - 2;
    }
    return out;
}

namespace {

GLSliceCiphertext row_sum(GLContext& ctx, const GLCiphertext& squares) { return gl_sum_columns(ctx, squares); }
GLSliceCiphertext row_sum(GLContext& ctx, const GLSliceCiphertext& squares) {
    GLSliceCiphertext sum = gl_clone(ctx, squares);
    if (sum.level() > 3) gl_modswitch_inplace(ctx, sum, 3);
    gl_sum_rows(ctx, sum);
    return sum;
}

template <class Ct>
void softmax(GLContext& ctx, std::span<Ct> y, std::span<const GLSoftmax* const> configs,
             std::vector<GLSliceCiphertext>* sink) {
    const size_t groups = configs.size(), rounds = configs.empty() ? 0 : configs[0]->inverse_root.size();
    if (!groups || y.size() % groups) throw std::invalid_argument("gl_softmax: one config per group of score ciphertexts");
    const size_t per = y.size() / groups;
    for (const GLSoftmax* config : configs)
        if (config->inverse_root.size() != rounds) throw std::invalid_argument("gl_softmax: unequal round counts");
    if (sink && !rounds) throw std::invalid_argument("gl_softmax: a sink column needs a normalizing round");
    const bool unpaired = std::any_of(configs.begin(), configs.end(), [](const GLSoftmax* c) { return c->unpaired_last_round; });
    const auto config = [&](size_t h) { return configs[h / per]; };
    const auto top = [&](size_t h) { return config(h)->top ? config(h)->top : ctx.schedule().application_top; };
    std::vector<Ct*> scores;
    std::vector<GLInterval> intervals;
    std::vector<size_t> tops;
    for (size_t h = 0; h < y.size(); ++h) {
        scores.push_back(&y[h]);
        intervals.push_back({config(h)->exponential.lo, config(h)->exponential.hi, true});
        tops.push_back(top(h));
    }
    refresh<Ct>(ctx, scores, intervals, tops);
    for (size_t h = 0; h < y.size(); ++h)
        gl_eval_poly_inplace(ctx, y[h], config(h)->exponential, /*input_normalized=*/true);
    std::vector<std::optional<GLSliceCiphertext>> sink_y(sink ? groups : 0);
    for (size_t k = 0; k < rounds; ++k) {
        std::vector<Ct*> lacking;
        std::vector<GLSliceCiphertext*> sinks;
        tops.clear();
        for (size_t h = 0; h < y.size(); ++h)
            if (y[h].level() < 2 + (k + 1 == rounds ? config(h)->output_level : 0)) {
                lacking.push_back(&y[h]);
                tops.push_back(top(h));
                if (sink && sink_y[h / per] && h % per == 0) sinks.push_back(&*sink_y[h / per]);
            }
        refresh<Ct>(ctx, lacking, std::vector<GLInterval>(lacking.size()), tops);
        refresh<GLSliceCiphertext>(ctx, sinks, std::vector<GLInterval>(sinks.size()), {}, k + 1 < rounds || !unpaired);
        // y^2 serves the row sums and the update (y r)^2 = y^2 r^2: one square per round.
        std::vector<GLSliceCiphertext> r;
        std::vector<Ct> squares;
        for (size_t h = 0; h < y.size(); ++h) {
            squares.push_back(gl_clone(ctx, y[h]));
            gl_square_inplace(ctx, squares[h]);
            if (h % per) {
                gl_add_inplace(ctx, r.back(), row_sum(ctx, squares[h]));
                continue;
            }
            r.push_back(row_sum(ctx, squares[h]));
            if (!sink) continue;
            if (!sink_y[h / per]) {
                gl_add_const_inplace(ctx, r.back(), 1.0);
                continue;
            }
            GLSliceCiphertext s = gl_clone(ctx, *sink_y[h / per]);
            gl_square_inplace(ctx, s);
            gl_add_inplace(ctx, r.back(), s);
        }
        const auto refresh_slices = [&](auto due, GLInterval (*interval)(const GLPolynomial&), auto level) {
            std::vector<GLSliceCiphertext*> slices;
            std::vector<GLInterval> slice_intervals;
            std::vector<size_t> levels;
            for (size_t g = 0; g < groups; ++g)
                if (due(g)) {
                    slices.push_back(&r[g]);
                    slice_intervals.push_back(interval(configs[g]->inverse_root[k]));
                    levels.push_back(level(g));
                }
            refresh<GLSliceCiphertext>(ctx, slices, slice_intervals, levels, k + 1 < rounds || !unpaired);
        };
        const auto root_levels = [&](size_t g) { return gl_polynomial_levels(configs[g]->inverse_root[k]); };
        refresh_slices([&](size_t g) { return r[g].level() < root_levels(g); }, row_sums,
                       [&](size_t g) { return std::min(top(g * per), y[g * per].level() + root_levels(g)); });
        for (size_t g = 0; g < groups; ++g) gl_eval_poly_inplace(ctx, r[g], configs[g]->inverse_root[k]);
        refresh_slices([&](size_t g) { return r[g].level() < y[g * per].level(); }, root_values,
                       [&](size_t g) { return y[g * per].level(); });
        for (size_t g = 0; g < groups; ++g) {
            if (sink) {
                if (sink_y[g]) gl_mul_inplace(ctx, *sink_y[g], r[g]);
                else sink_y[g].emplace(gl_clone(ctx, r[g]));
                gl_square_inplace(ctx, *sink_y[g]);
            }
            gl_square_inplace(ctx, r[g]);
            for (size_t h = g * per; h < (g + 1) * per; ++h) {
                y[h] = std::move(squares[h]);
                gl_mul_inplace(ctx, y[h], r[g]);
            }
        }
    }
    for (auto& s : sink_y) sink->push_back(std::move(*s));
}

}  // namespace

void gl_softmax_inplace(GLContext& ctx, std::span<GLCiphertext> y, std::span<const GLSoftmax* const> configs,
                        std::vector<GLSliceCiphertext>* sink) {
    softmax(ctx, y, configs, sink);
}

void gl_softmax_inplace(GLContext& ctx, std::span<GLSliceCiphertext> y, std::span<const GLSoftmax* const> configs,
                        std::vector<GLSliceCiphertext>* sink) {
    softmax(ctx, y, configs, sink);
}

GLPlaintext gl_key_mask(GLContext& ctx, std::span<const size_t> valid, size_t level, double fill) {
    if (valid.size() != ctx.params().getPhi() ||
        std::any_of(valid.begin(), valid.end(), [&](size_t length) { return length > ctx.params().getN(); }))
        throw std::invalid_argument("gl_key_mask: invalid key lengths");
    MyVector<MyVector<Complex>> rows(valid.size(), MyVector<Complex>(ctx.params().getN()));
    for (size_t w = 0; w < rows.size(); ++w)
        for (size_t y = 0; y < rows[w].size(); ++y)
            rows[w][y] = fill == 0 ? double(y < valid[w]) : (y < valid[w] ? 0 : fill);
    return gl_encode_rows(ctx, rows, level);
}

void gl_attention_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> acc, std::span<const GLCiphertext> hidden,
                             const GLAttention& attention, size_t numerator_level, const GLObserver& observe) {
    const auto ended = [&](const char* stage) { if (observe) observe(stage, {}); };
    const auto project = [&](const GLPairedLinear& layer) {
        if (layer.out_tiles != 1) throw std::invalid_argument("gl_attention: a head projects to one tile");
        return gl_paired_linear_tile(ctx, hidden, layer, 0);
    };
    // Heads go in pairs so their softmax refreshes share complex bootstraps.
    const size_t n = ctx.params().getN(), kGroup = n * n * ctx.params().getPhi() <= size_t{128} * 128 * 256 ? 2 : 1;
    const size_t heads = attention.query.size();
    for (size_t first = 0; first < heads; first += kGroup) {
        const size_t last = std::min(first + kGroup, heads);
        std::vector<GLCiphertext> scores;
        std::vector<const GLSoftmax*> configs;
        for (size_t h = first; h < last; ++h) {
            GLCiphertext a = [&] {
                GLCiphertext q = project(attention.query[h]), k = project(attention.key[h]);
                ended("QKV projections");
                return gl_ccmm(ctx, q, k, /*consume=*/true);
            }();
            if (attention.mask) {
                gl_mul_plain_inplace(ctx, a, *attention.mask);
                if (attention.fill) gl_add_plain_inplace(ctx, a, *attention.fill);
            }
            gl_y_stc_inplace(ctx, a);
            scores.push_back(std::move(a));
            configs.push_back(&attention.softmax[h]);
            ended("attention scores");
        }
        gl_softmax_inplace(ctx, scores, configs);
        ended("softmax");
        for (size_t h = first; h < last; ++h) {
            GLCiphertext a = std::move(scores[h - first]);
            // A V as A (V^H)^H: V^H's projection takes the Y StC level instead of a Y CtS.
            GLCiphertext value = project(attention.value[h]);
            ended("QKV projections");
            gl_drop_to(ctx, a, numerator_level);
            if (value.level() > numerator_level + 1) gl_modswitch_inplace(ctx, value, numerator_level + 1);
            gl_conj_transpose_inplace(ctx, value);
            gl_y_stc_inplace(ctx, value);
            const GLCiphertext av = gl_ccmm(ctx, a, value, /*consume=*/true);
            ended("attention heads");
            gl_paired_linear_accumulate(ctx, acc, std::span(&av, 1), attention.output[h]);
            ended("output projection");
        }
    }
}
