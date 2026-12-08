#include "gl/ai/bert/gl_bert.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("gl_bert: " + message); }

std::vector<double> transposed(std::span<const double> w, size_t width, size_t r0, size_t rows, size_t c0,
                               size_t cols) {
    std::vector<double> t(rows * cols);
    for (size_t c = 0; c < cols; ++c)
        for (size_t r = 0; r < rows; ++r) t[c * rows + r] = w[(r0 + r) * width + c0 + c];
    return t;
}

// (gamma x + beta) W + b = x W' + b'.
void fold_affine(std::vector<double>& w, std::vector<double>& b, size_t in, size_t out,
                 std::span<const double> gamma, std::span<const double> beta) {
    if (gamma.empty()) return;
    for (size_t i = 0; i < in; ++i)
        for (size_t c = 0; c < out; ++c) {
            b[c] += beta[i] * w[i * out + c];
            w[i * out + c] *= gamma[i];
        }
}

void scale_all(std::vector<double>& v, double factor) {
    for (double& x : v) x *= factor;
}

void drop_all(GLContext& ctx, std::vector<GLCiphertext>& tiles, size_t level) {
    for (GLCiphertext& tile : tiles) gl_drop_to(ctx, tile, level);
}

void bootstrap_all(GLContext& ctx, std::vector<GLCiphertext>& tiles, double bound, size_t level) {
    for (GLCiphertext& tile : tiles)
        gl_bootstrap_inplace(ctx, tile, {.kind = GLBootstrapKind::EvalModComplex, .interval = {-bound, bound},
                                         .level = level ? std::optional<size_t>(level) : std::nullopt});
}

size_t head_input(const GLLayerCalibration& head) { return gl_polynomial_depth(head.activation) + 2; }

// |l1 - l0| <= |w1 - w0|_1 + |b1 - b0|; 5% covers the encrypted tanh's overshoot and noise.
GLArgmaxParams prediction_params(const GLLayerWeights& head) {
    if (head.b_down.size() != 2) fail("the prediction takes two classes");
    const size_t f = head.w_down.size() / 2;
    double bound = std::abs(head.b_down[1] - head.b_down[0]);
    for (size_t i = 0; i < f; ++i) bound += std::abs(head.w_down[f + i] - head.w_down[i]);
    return {.bound = 1.05 * bound, .gap = 1.0 / 20000};
}

}  // namespace

GLLevels gl_bert_levels(size_t application_top, const GLLayerCalibration& c) {
    size_t exp_depth = 0;
    for (const GLSoftmax& s : c.softmax) exp_depth = std::max(exp_depth, gl_polynomial_depth(s.exponential));
    const size_t softmax = exp_depth + 2 * c.softmax.front().inverse_root.size(), act = gl_polynomial_depth(c.activation);
    GLLevels levels;
    levels.top = std::min(application_top, std::max(softmax, act) + 4);
    if (levels.top < softmax + 4) fail("the application top is too low for the softmax");
    levels.numerator = levels.top - softmax;
    levels.attention = levels.numerator + 2;
    levels.ffn = act + 4;
    if (levels.ffn > levels.top) fail("the application top is too low for the activation");
    levels.output = levels.top;
    return levels;
}

GLRequirements gl_bert_requirements(size_t application_top, std::span<const GLLayerCalibration> layers) {
    GLRequirements req{.slice_bootstrap = true};
    const auto add_interval = [&](GLInterval interval) { gl_push_unique(req.bootstrap_intervals, interval); };
    const auto add_level = [&](size_t level) {
        if (level < application_top) gl_push_unique(req.bootstrap_levels, level);
    };
    for (const GLLayerCalibration& c : layers) {
        const GLLevels levels = gl_bert_levels(application_top, c);
        const size_t l = levels.attention, lv = levels.numerator;
        for (const GLMatmulLevels mm : {GLMatmulLevels{l - 1, l - 2}, GLMatmulLevels{lv, lv - 1}})
            gl_push_unique(req.ccmm, mm);
        gl_push_unique(req.conj_transposes, lv + 1);
        for (const GLSoftmax& s : c.softmax)
            for (const GLInterval& i : s.bootstrap_intervals()) add_interval(i);
        add_interval(c.norm1.bootstrap_interval());
        add_interval(c.norm2.bootstrap_interval());
        add_interval({-c.bound1, c.bound1});
        for (const size_t level : c.softmax.front().bootstrap_levels(levels.top)) add_level(level);
        add_level(levels.top);
        add_level(c.norm1.bootstrap_level(lv - 2));
        add_level(c.norm2.bootstrap_level(levels.ffn - gl_polynomial_depth(c.activation) - 2));
        add_level(levels.attention);
        add_level(levels.ffn);
    }
    return req;
}

GLLayer gl_prepare_bert_layer(GLContext& ctx, GLOnes& ones, const GLLayerWeights& w, const GLLayerCalibration& c,
                              const GLLevels& levels, std::span<const double> input_gamma,
                              std::span<const double> input_beta, std::span<const size_t> valid) {
    const size_t f = w.hidden, heads = w.heads, dh = w.head_dim, inter = w.intermediate;
    const auto xw = GLMessageEncodingState::xw(), xyw = GLMessageEncodingState::xyw();
    if (c.softmax.size() != heads) fail("one softmax per head");
    GLLayer layer{.levels = levels, .norm1 = c.norm1, .norm2 = c.norm2, .bound1 = c.bound1, .bound2 = c.bound2};
    const double d1 = layer.norm1.input_divisor(), d2 = layer.norm2.input_divisor();
    const size_t l = levels.attention, lv = levels.numerator;
    std::vector<double> unit(f, 1.0), zero(f, 0.0);
    const std::span<const double> gamma = input_gamma.empty() ? std::span<const double>(unit) : input_gamma;
    const std::span<const double> beta = input_beta.empty() ? std::span<const double>(zero) : input_beta;

    GLAttention& attention = layer.attention;
    for (size_t h = 0; h < heads; ++h) {
        const auto project = [&](const MyVector<double>& wt, const MyVector<double>& bias, double factor) {
            std::vector<double> wh = transposed(wt, f, h * dh, dh, 0, f);
            std::vector<double> bh(bias.begin() + h * dh, bias.begin() + (h + 1) * dh);
            fold_affine(wh, bh, f, dh, gamma, beta);
            scale_all(wh, factor);
            scale_all(bh, factor);
            return gl_prepare_paired_linear(ctx, wh, f, dh, bh, l, xw, xyw, &ones, /*conjugate_output=*/true);
        };
        std::vector<double> wo = transposed(w.wo, heads * dh, 0, f, h * dh, dh), bo;
        scale_all(wo, 1.0 / d1);
        if (h == 0) {
            bo.assign(w.bo.begin(), w.bo.end());
            for (size_t i = 0; i < f; ++i) bo[i] = (bo[i] + beta[i]) / d1;
        }
        attention.query.push_back(project(w.wq, w.bq, 1.0 / std::sqrt(double(dh))));
        attention.key.push_back(project(w.wk, w.bk, 1.0));
        attention.value.push_back(project(w.wv, w.bv, 1.0));
        attention.output.push_back(gl_prepare_paired_linear(ctx, wo, dh, f, bo, lv - 1, xyw, xw, &ones));
        attention.softmax.push_back(c.softmax[h]);
        attention.softmax.back().top = levels.top;
    }
    if (l < 3 || !std::isfinite(c.fill)) fail("invalid attention level or fill");
    attention.mask.emplace(gl_key_mask(ctx, valid, l - 2, 0));
    if (c.fill != 0) attention.fill.emplace(gl_key_mask(ctx, valid, l - 3, c.fill));
    std::vector<double> gain(gamma.begin(), gamma.end());
    scale_all(gain, 1.0 / d1);
    layer.attention_residual = gl_prepare_paired_scale(ctx, gain, xw, xw);

    std::vector<double> w1 = transposed(w.w_up, f, 0, inter, 0, f), b1(w.b_up.begin(), w.b_up.end());
    std::vector<double> w2 = transposed(w.w_down, inter, 0, f, 0, inter), b2(w.b_down.begin(), w.b_down.end());
    fold_affine(w1, b1, f, inter, w.norm1, w.norm1_bias);
    scale_all(w2, 1.0 / d2);
    for (size_t i = 0; i < f; ++i) b2[i] = (b2[i] + w.norm1_bias[i]) / d2;
    gain.assign(w.norm1.begin(), w.norm1.end());
    scale_all(gain, 1.0 / d2);
    // GELU's linear part (z1 W1 + b1) / 2 reaches the output through the residual product.
    std::vector<double> shortcut(f * f, 0.0);
#pragma omp parallel for
    for (size_t i = 0; i < f; ++i) {
        for (size_t k = 0; k < inter; ++k) {
            const double a = 0.5 * w1[i * inter + k];
            for (size_t o = 0; o < f; ++o) shortcut[i * f + o] += a * w2[k * f + o];
        }
        shortcut[i * f + i] += gain[i];
    }
    for (size_t k = 0; k < inter; ++k)
        for (size_t o = 0; o < f; ++o) b2[o] += 0.5 * b1[k] * w2[k * f + o];
    layer.ffn_residual = gl_prepare_paired_linear(ctx, shortcut, f, f, {}, levels.ffn, xw, xw);
    layer.ffn = gl_prepare_feed_forward(ctx, ones, w1, b1, f, inter, c.activation, w2, b2, f, levels.ffn);
    return layer;
}

std::vector<GLCiphertext> gl_bert_layer(GLContext& ctx, std::vector<GLCiphertext> input, const GLLayer& layer,
                                        const GLObserver& observe) {
    const GLLevels& lv = layer.levels;
    drop_all(ctx, input, lv.attention);
    std::vector<GLPcmmAccumulator> acc(input.size());
    gl_attention_accumulate(ctx, acc, input, layer.attention, lv.numerator, observe);
    gl_paired_scale_accumulate(ctx, acc, input, layer.attention_residual);
    input.clear();
    std::vector<GLCiphertext> h = gl_pcmm_finish_all(ctx, acc);
    if (observe) observe("attention residual", h);
    gl_layernorm_inplace(ctx, h, layer.norm1);
    bootstrap_all(ctx, h, layer.bound1, lv.ffn);
    if (observe) observe("attention LayerNorm", h);

    drop_all(ctx, h, lv.ffn);
    acc = std::vector<GLPcmmAccumulator>(h.size());
    gl_feed_forward_accumulate(ctx, acc, h, layer.ffn, observe);
    gl_paired_linear_accumulate(ctx, acc, h, layer.ffn_residual);
    h.clear();
    std::vector<GLCiphertext> out = gl_pcmm_finish_all(ctx, acc);
    if (observe) observe("FFN residual", out);
    gl_layernorm_inplace(ctx, out, layer.norm2);
    bootstrap_all(ctx, out, layer.bound2, lv.output);
    return out;
}

GLRequirements gl_bert_model_requirements(size_t application_top, std::span<const GLLayerWeights> weights,
                                          std::span<const GLLayerCalibration> calibration, bool sanitize) {
    if (weights.size() < 2 || calibration.size() != weights.size()) fail("the layers and the head");
    GLRequirements req = gl_bert_requirements(application_top, calibration.first(calibration.size() - 1));
    const size_t head = head_input(calibration.back());
    if (head < application_top) gl_push_unique(req.bootstrap_levels, head);
    if (sanitize) gl_argmax_requirements(req, prediction_params(weights.back()));
    return req;
}

GLModel gl_prepare_bert_model(GLContext& ctx, std::span<const GLLayerWeights> weights,
                              std::span<const GLLayerCalibration> calibration, std::span<const size_t> valid,
                              bool sanitize) {
    if (weights.size() < 2 || calibration.size() != weights.size()) fail("the layers and the head");
    const size_t top = ctx.schedule().application_top, f = weights.front().hidden, layers = weights.size() - 1;
    GLModel model;
    std::span<const double> gamma, beta;
    for (size_t i = 0; i < layers; ++i) {
        const GLLayerCalibration& c = calibration[i];
        model.layers.push_back(
            gl_prepare_bert_layer(ctx, model.ones, weights[i], c, gl_bert_levels(top, c), gamma, beta, valid));
        gamma = weights[i].norm2;
        beta = weights[i].norm2_bias;
    }
    const GLLayerWeights& head = weights.back();
    std::vector<double> w1 = transposed(head.w_up, f, 0, f, 0, f), b1(head.b_up.begin(), head.b_up.end()), w2(f),
                        b2{0.0};
    fold_affine(w1, b1, f, f, gamma, beta);
    if (head.b_down.size() != 2) fail("the head takes two classes");
    for (size_t i = 0; i < f; ++i) w2[i] = head.w_down[f + i] - head.w_down[i];
    b2[0] = head.b_down[1] - head.b_down[0];
    model.head_level = head_input(calibration.back());
    model.head = gl_prepare_feed_forward(ctx, model.ones, w1, b1, f, f, calibration.back().activation, w2, b2, 1,
                                         model.head_level);
    if (sanitize) model.prediction.emplace(gl_prepare_sign(ctx, prediction_params(head)));
    for (size_t i = 0; i < layers; ++i)
        model.layers[i].levels.output = i + 1 < layers ? model.layers[i + 1].levels.attention : model.head_level;
    return model;
}

GLCiphertext gl_bert_infer(GLContext& ctx, std::vector<GLCiphertext> input, const GLModel& model,
                           const GLObserver& observe) {
    for (const GLLayer& layer : model.layers) {
        input = gl_bert_layer(ctx, std::move(input), layer, observe);
        if (observe) observe("layer output", input);
    }
    drop_all(ctx, input, model.head_level);
    std::vector<GLCiphertext> logits = gl_feed_forward(ctx, input, model.head);
    return std::move(logits.front());
}

std::pair<GLSliceCiphertext, double> gl_bert_predict(GLContext& ctx, const GLCiphertext& logits, const GLModel& model,
                                                     const GLArgmaxObserver& observe) {
    return gl_private_argmax(ctx, gl_extract_column(ctx, logits, 0), *model.prediction, observe);
}
