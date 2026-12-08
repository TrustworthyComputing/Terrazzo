#include "gl/ai/llama3-8b/gl_llama.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("gl_llama: " + message); }

// Gate and up take 2 baby steps, halving the FFN's peak.
constexpr size_t kAttention = 5, kBabies = 4, kFfnBabies = 2;
constexpr size_t kDecodeLinear = 6, kDecodeOutput = 2, kDecodeBabies = 32, kNextTokenLevel = 3;

GLSoftmax softmax(const GLSoftmax& calibrated) {
    GLSoftmax s = calibrated;
    s.unpaired_last_round = true;
    s.output_level = kAttention - 1;
    return s;
}

std::vector<int32_t> per_pair(size_t f, size_t group, size_t dh) {
    std::vector<int32_t> out(f);
    for (size_t o = 0; o < f; ++o) {
        const size_t p = o / (2 * dh), c = o % (2 * dh);
        out[o] = c < dh ? int32_t((2 * p / group) * dh + c) : -1;
    }
    return out;
}

// z = a + i b -> (2 a, 2 b) = (z + conj z, i (conj z - z)), no level.
std::pair<GLSliceCiphertext, GLSliceCiphertext> split_doubled(GLContext& ctx, GLSliceCiphertext z) {
    GLSliceCiphertext c = gl_clone(ctx, z);
    gl_conjugate_inplace(ctx, c);
    GLSliceCiphertext im = gl_clone(ctx, c);
    gl_sub_inplace(ctx, im, z);
    gl_mul_i_inplace(ctx, im);
    gl_add_inplace(ctx, z, c);
    return {std::move(z), std::move(im)};
}
GLSliceCiphertext merge(GLContext& ctx, const GLSliceCiphertext& a, const GLSliceCiphertext& b) {
    GLSliceCiphertext z = gl_clone(ctx, b);
    gl_mul_i_inplace(ctx, z);
    gl_add_inplace(ctx, z, a);
    return z;
}

// Special tokens except <|end_of_text|> get logit 0.
GLMatrixView head_chunk(GLContext& ctx, const GLMatrix& head, size_t c0, size_t out) {
    GLMatrixView v{.matrix = gl_matrix_rows(ctx, head, c0, out), .out = std::vector<int32_t>(out), .transposed = true};
    for (size_t o = 0; o < out; ++o) v.out[o] = c0 + o >= kGlLlamaBos && c0 + o != kGlLlamaEos ? -1 : int32_t(o);
    return v;
}

template <class Ct>
Ct normalized(GLContext& ctx, const Ct& h, const GLLayerNorm& norm, double bound, size_t level,
              const GLObserver& observe = {}, const char* stage = nullptr) {
    Ct x = gl_clone(ctx, h);
    if constexpr (std::is_same_v<Ct, GLCiphertext>) {
        gl_layernorm_inplace(ctx, std::span(&x, 1), norm);
        if (observe) observe(stage, std::span(&x, 1));
    } else {
        gl_layernorm_inplace(ctx, x, norm);
    }
    gl_bootstrap_inplace(ctx, x, {.kind = GLBootstrapKind::EvalModComplex, .interval = {-bound, bound}, .level = level});
    return x;
}

// z C + rot(z, n/2) S: rotate_half with the first half's sign folded into S.
template <class Ct>
void rope(GLContext& ctx, Ct& z, const std::pair<GLPlaintext, GLPlaintext>& cosine_sine) {
    Ct half = gl_clone(ctx, z);
    if constexpr (std::is_same_v<Ct, GLCiphertext>) gl_rotate_y_inplace(ctx, half, int64_t(ctx.params().getN() / 2));
    else gl_rotate_x_inplace(ctx, half, int64_t(ctx.params().getN() / 2));
    gl_mul_plain_inplace(ctx, half, cosine_sine.second);
    gl_mul_plain_inplace(ctx, z, cosine_sine.first);
    gl_add_inplace(ctx, z, half);
}

GLArgmaxParams next_token_params() {
    return {.bound = 4.0 * kGlLlamaLogitBound, .gap = kGlLlamaResolution / (2.0 * kGlLlamaLogitBound)};
}

std::vector<std::pair<int64_t, int64_t>> next_token_steps(size_t n, size_t phi) {
    std::vector<std::pair<int64_t, int64_t>> steps;
    for (size_t r = kGlLlamaBlocks / 2; r >= 1; r /= 2) steps.push_back({0, int64_t(r * phi / kGlLlamaBlocks)});
    for (size_t k = n / 2; k >= 1; k /= 2) steps.push_back({int64_t(k), 0});
    return steps;
}

std::array<GLPairedLinear*, 7> projections(GLLayer& l) {
    GLAttention& a = l.attention;
    return {&a.query[0], &a.key[0], &a.value[0], &a.output[0], &l.ffn.gate, &l.ffn.up, &l.ffn.down};
}
std::array<std::optional<GLPlaintext>*, 4> plaintexts(GLLayer& l) {
    return {&l.attention.mask, &l.attention.fill, &l.attention.sink_key, &l.attention.sink_value};
}
std::array<GLSliceLinear*, 7> slices(GLLayer& l) {
    auto& d = l.decode;
    return {&d.q, &d.k, &d.v, &d.o, &d.gate, &d.up, &d.down};
}

}  // namespace

GLLevels gl_llama_levels(const GLLayerCalibration& c) {
    GLLevels levels;
    levels.attention = kAttention;
    levels.ffn = gl_polynomial_depth(c.activation) + 4;
    const GLSoftmax& s = c.softmax.front();
    const size_t softmax = gl_polynomial_depth(s.exponential) + 2 * std::min<size_t>(s.inverse_root.size(), 2);
    const size_t rms_refresh = 1 + gl_polynomial_depth(c.norm1.inverse_root) + 1 + 3;
    levels.top = std::max({softmax + 4, levels.ffn, rms_refresh});
    return levels;
}

size_t gl_llama_head_level(const GLLayerCalibration& head, bool sanitize) {
    return head.norm1.bootstrap_level(3 + (sanitize ? 1 : 0));
}

GLRequirements gl_llama_requirements(size_t application_top, const GLLayerWeights& w,
                                     std::span<const GLLayerCalibration> layers, size_t phi,
                                     const GLLayerCalibration* head, bool sanitize, bool generation) {
    const size_t a = kAttention, final_level = head ? gl_llama_head_level(*head, sanitize) : 0;
    GLRequirements req{.ccmm = {{a - 2, a - 3}}, .slice_bootstrap = true};
    req.conj_transposes = {a - 2};
    size_t projections = 0, halvings = final_level;
    for (const GLLayerCalibration& c : layers) {
        projections = std::max(projections, gl_llama_levels(c).ffn);
        halvings = std::max(halvings, c.norm1.bootstrap_level(1));
    }
    const auto use = [&](int64_t step, size_t level) {
        gl_require_rotation(req.w_rotations, req.w_rotation_levels, step, level);
    };
    for (const auto [babies, input] : {std::pair{kBabies, a}, std::pair{kFfnBabies, projections}}) {
        const std::vector<int64_t> steps = gl_blocked_linear_rotations(phi, kGlLlamaBlocks, babies);
        for (size_t i = 0; i < steps.size(); ++i) use(steps[i], i + 1 < babies ? input : input - 1);
    }
    for (size_t r = kGlLlamaBlocks / 2; r >= 1; r /= 2) use(int64_t(r * phi / kGlLlamaBlocks), halvings);
    req.conjugation_level = std::max(projections, final_level);
    for (const GLLayerCalibration& c : layers) {
        if (application_top < gl_llama_levels(c).top) fail("the application top is too low for the layer");
        std::vector<size_t> landing;
        for (const GLSoftmax* calibrated : {&c.softmax.front(), generation ? &c.decode_softmax : nullptr}) {
            if (!calibrated) continue;
            const GLSoftmax s = softmax(*calibrated);
            for (const GLInterval& i : s.bootstrap_intervals()) gl_push_unique(req.bootstrap_intervals, i);
            for (const size_t level : s.bootstrap_levels(application_top)) landing.push_back(level);
        }
        for (const double b : {c.bound1, c.bound2}) gl_push_unique(req.bootstrap_intervals, GLInterval{-b, b});
        for (const GLLayerNorm* norm : {&c.norm1, &c.norm2}) {
            gl_push_unique(req.bootstrap_intervals, norm->bootstrap_interval());
            landing.push_back(norm->bootstrap_level(1));
        }
        landing.push_back(a);
        landing.push_back(gl_llama_levels(c).ffn);
        for (const size_t level : landing)
            if (level < application_top) gl_push_unique(req.bootstrap_levels, level);
    }
    if (generation) {
        gl_slice_linear_requirements(req, phi, kGlLlamaBlocks, kDecodeBabies, kDecodeLinear);
        for (int64_t s = 1; s < int64_t(w.head_dim); s *= 2)
            gl_require_rotation(req.x_rotations, req.x_rotation_levels, s,
                                std::max<size_t>(3, head ? final_level - 1 : 0));
        gl_require_rotation(req.x_rotations, req.x_rotation_levels, int64_t(w.head_dim / 2), kDecodeLinear - 1);
        gl_push_unique(req.bootstrap_intervals, GLInterval{-0.5, 0.5});
        for (const GLLayerCalibration& c : layers) {
            gl_push_unique(req.bootstrap_intervals, GLInterval{-2 * c.decode_context, 2 * c.decode_context});
            const size_t ffn = gl_llama_levels(c).ffn;
            for (const size_t level : {kDecodeLinear, kDecodeOutput, ffn - gl_polynomial_depth(c.activation), ffn - 1})
                if (level < application_top) gl_push_unique(req.bootstrap_levels, level);
        }
    }
    if (head) {
        if (application_top < final_level) fail("the application top is too low for the final RMSNorm");
        gl_push_unique(req.bootstrap_intervals, GLInterval{-head->bound1, head->bound1});
        if (final_level < application_top) gl_push_unique(req.bootstrap_levels, final_level);
        if (sanitize)
            gl_tournament_requirements(req, next_token_params(), next_token_steps(w.head_dim, phi), kNextTokenLevel);
    }
    return req;
}

GLLayer gl_prepare_llama_layer(GLContext& ctx, const GLLayerWeights& w, const GLLayerCalibration& c,
                               std::span<const double> prefix, bool generation) {
    const size_t n = ctx.params().getN(), phi = ctx.params().getPhi(), blocks = kGlLlamaBlocks, b = kBabies;
    const size_t f = w.hidden, dh = w.head_dim, heads = w.heads, kv = w.kv_heads, inter = w.intermediate;
    const size_t group = heads / kv, examples = phi / blocks;
    if (dh != n || f != 2 * n * blocks || inter % (2 * n) || heads % 2 || group % 2 || prefix.size() != f)
        fail("needs head width n, one tile of W blocks per state and pairs of query heads sharing a key/value head");
    const GLLevels levels = gl_llama_levels(c);
    if (ctx.schedule().application_top < levels.top) fail("the application top is too low for the layer");
    const size_t a = levels.attention;
    const auto xw = GLMessageEncodingState::xw(), xyw = GLMessageEncodingState::xyw();
    GLLayer layer{.levels = levels, .norm1 = c.norm1, .norm2 = c.norm2, .bound1 = c.bound1, .bound2 = c.bound2};
    GLAttention& attention = layer.attention;
    attention.softmax.push_back(softmax(c.softmax.front()));
    layer.decode.softmax = softmax(c.decode_softmax);
    layer.decode.context = c.decode_context, layer.decode.fill = c.fill;
    const auto slice = [&](GLMatrixView v, bool real_inputs = false) {
        return gl_prepare_slice_linear(ctx, v, blocks, kDecodeBabies, real_inputs);
    };
    const auto stage = [&](std::span<const double> m, size_t out, std::span<const double> gain, double factor,
                           std::span<const double> out_signs = {}) {
        GLMatrixAxis in{.signs = c.signs1};
        for (const double g : gain) in.scale.push_back(g * factor);
        layer.weights.push_back(gl_stage_matrix(ctx, m, out, m.size() / out, {.signs = {out_signs.begin(), out_signs.end()}}, in));
        return GLMatrixView{.matrix = layer.weights.back(), .transposed = true};
    };

    // gamma1 and Q1^T fold into the inputs, Q2 into each value head, 1 / (2 sqrt(dh)) into q.
    {
        const GLMatrixView wq = stage(w.wq, heads * dh, w.norm1, 0.5 / std::sqrt(double(dh)));
        GLMatrixView wkp = stage(w.wk, kv * dh, w.norm1, 1.0), wvp = stage(w.wv, kv * dh, w.norm1, 1.0, c.signs2);
        wkp.out = wvp.out = per_pair(f, group, dh);
        attention.query.push_back(gl_prepare_blocked_linear(ctx, wq, xw, xyw, blocks, b, false, false));
        attention.key.push_back(gl_prepare_blocked_linear(ctx, wkp, xw, xyw, blocks, b, false, true));
        attention.value.push_back(gl_prepare_blocked_linear(ctx, wvp, xw, xyw, blocks, b, false, true));
        if (generation) {
            GLMatrixView half = wq;
            half.scale = 0.5;
            layer.decode.q = slice(half), layer.decode.k = slice(wkp), layer.decode.v = slice(wvp);
        }
    }

    {
        Matrix mask(n, MyVector<Complex>(n)), fill(n, MyVector<Complex>(n));
        for (size_t t = 0; t < n; ++t)
            for (size_t j = 0; j < n; ++j) {
                mask[t][j] = j <= t ? 1.0 : 0.0;
                fill[t][j] = j <= t ? Complex(0.0) : 0.5 * c.fill * Complex(1.0, 1.0);
            }
        attention.mask.emplace(gl_encode(ctx, MyVector<Matrix>(phi, mask), a - 3, xyw));
        attention.fill.emplace(gl_encode(ctx, MyVector<Matrix>(phi, fill), a - 4, xyw));
    }

    {
        double ms = 0.0;
        for (const double v : prefix) ms += v * v / double(f);
        std::vector<double> x(f), key(kv * dh, 0.0), value(kv * dh, 0.0);
        for (size_t i = 0; i < f; ++i) x[i] = prefix[i] / std::sqrt(ms + w.epsilon) * w.norm1[i];
        for (size_t i = 0; i < f; ++i)
            for (size_t o = 0; o < kv * dh; ++o) {
                key[o] += x[i] * w.wk[o * f + i];
                value[o] += x[i] * w.wv[o * f + i];
            }
        gl_rotate_rows(value, dh, c.signs2, false);
        MyVector<MyVector<Complex>> keys(phi, MyVector<Complex>(n)), values = keys;
        for (size_t s = 0; s < phi; ++s)
            for (size_t y = 0; y < n; ++y) {
                const size_t head = 2 * (s / examples) / group;
                keys[s][y] = -key[head * dh + y];
                values[s][y] = value[head * dh + y];
            }
        attention.sink_key.emplace(gl_encode_rows(ctx, keys, a - 2));
        attention.sink_value.emplace(gl_encode_rows(ctx, values, a - 2));
        if (generation) {
            layer.decode.sink_key.emplace(gl_encode_column(ctx, keys, kDecodeLinear - 2));
            for (auto& column : values)
                for (Complex& x : column) x *= 2.0;
            layer.decode.sink_value.emplace(gl_encode_column(ctx, values, a - 1));
        }
    }

    {
        layer.weights.push_back(gl_stage_matrix(ctx, w.wo, f, heads * dh, {.signs = c.signs1}, {.signs = c.signs2}));
        GLMatrixView wo{.matrix = layer.weights.back(), .transposed = true};
        attention.output.push_back(gl_prepare_blocked_linear(ctx, wo, xyw, xw, blocks, b, false, false));
        wo.scale = 0.5;
        if (generation) layer.decode.o = slice(wo);
    }

    {
        GLFeedForward& ffn = layer.ffn;
        ffn.activation = c.activation;
        const double r = c.activation.hi;
        const GLMatrixView gate = stage(w.w_gate, inter, w.norm2, 0.5 / r), up = stage(w.w_up, inter, w.norm2, 1.0);
        ffn.gate = gl_prepare_blocked_linear(ctx, gate, xw, xw, blocks, kFfnBabies, false, false);
        ffn.up = gl_prepare_blocked_linear(ctx, up, xw, xw, blocks, kFfnBabies, false, false);
        if (generation) layer.decode.gate = slice(gate), layer.decode.up = slice(up);
        layer.weights.push_back(gl_stage_matrix(ctx, w.w_down, f, inter, {.signs = c.signs1}));
        GLMatrixView down{.matrix = layer.weights.back(),
                          .in = std::vector<int32_t>(2 * ffn.gate.out_tiles * blocks * n),
                          .transposed = true,
                          .scale = 0.25};
        for (size_t row = 0; row < down.in.size(); ++row) {
            const size_t j = row / (n * blocks), m = row / n % blocks, y = row % n;
            const size_t hidden = 2 * n * (blocks * (j / 2) + m) + n * (j % 2) + y;
            down.in[row] = hidden < inter ? int32_t(hidden) : -1;
        }
        ffn.down = gl_prepare_blocked_linear(ctx, down, xw, xw, blocks, b, true, false);
        if (generation) layer.decode.down = slice(down, true);
    }
    return layer;
}

void gl_llama_stage(GLContext& ctx, GLLayer& layer, bool release) {
    // Blocked operands are rebuilt from the staged matrices when streamed in.
    if (release)
        for (GLPairedLinear* p : projections(layer)) p->p.clear(), p->q.clear();
    for (std::optional<GLPlaintext>* p : plaintexts(layer)) gl_stage(ctx, **p, release);
    if (layer.decode.q.table.state)
        for (GLSliceLinear* s : slices(layer)) gl_stage(ctx, s->table, release);
}

void gl_llama_drop_prompt_tables(GLLayer& layer) {
    for (GLPairedLinear* p : projections(layer)) *p = GLPairedLinear{};
    for (std::optional<GLPlaintext>* p : plaintexts(layer)) p->reset();
}

void gl_llama_prefetch(GLContext& ctx, GLLayer& layer, bool kv) {
    for (const GLMatrix& m : layer.weights) gl_prefetch(ctx, m);
    if (kv)
        for (auto* tile : {&layer.kv, &layer.generated_kv})
            if (*tile) gl_prefetch(ctx, **tile);
}

void gl_llama_stream_in(GLContext& ctx, GLLayer& next, GLLayer& previous, bool decode) {
    if (decode) {
        const auto to = slices(next), from = slices(previous);
        for (size_t i = 0; i < to.size(); ++i) gl_stream_in(ctx, to[i]->table, from[i]->table);
        return;
    }
    const auto to = projections(next), from = projections(previous);
    for (size_t i = 0; i < to.size(); ++i) gl_stream_in(ctx, *to[i], *from[i]);
    const auto pt_to = plaintexts(next), pt_from = plaintexts(previous);
    for (size_t i = 0; i < pt_to.size(); ++i) gl_stream_in(ctx, **pt_to[i], **pt_from[i]);
}

void gl_prepare_llama_rope(GLContext& ctx, GLModel& model, const GLLayerWeights& w) {
    const size_t n = ctx.params().getN(), phi = ctx.params().getPhi(), dh = w.head_dim;
    Matrix cosine(n, MyVector<Complex>(n)), sine(n, MyVector<Complex>(n));
    for (size_t t = 0; t < n; ++t)
        for (size_t j = 0; j < n; ++j) {
            const double angle = double(1 + t) * std::pow(w.rope_theta, -2.0 * double(j % (dh / 2)) / double(dh));
            cosine[t][j] = std::cos(angle);
            sine[t][j] = (j < dh / 2 ? -1.0 : 1.0) * std::sin(angle);
        }
    const auto xyw = GLMessageEncodingState::xyw();
    model.rope.emplace(gl_encode(ctx, MyVector<Matrix>(phi, cosine), kAttention - 1, xyw),
                       gl_encode(ctx, MyVector<Matrix>(phi, sine), kAttention - 1, xyw));
    model.generation.rope_theta = w.rope_theta;
}

void gl_prepare_llama_head(GLContext& ctx, GLModel& model, const GLLayerWeights& head,
                           const GLLayerCalibration& calibration, std::span<const double> signs1, bool sanitize,
                           std::span<const double> embeddings) {
    const size_t n = ctx.params().getN(), phi = ctx.params().getPhi(), examples = phi / kGlLlamaBlocks;
    const size_t vocab = head.w_up.size() / head.hidden;
    model.norm = calibration.norm1;
    model.bound = calibration.bound1;
    model.head_level = gl_llama_head_level(calibration, sanitize);
    const GLMatrix staged = gl_stage_matrix(ctx, head.w_up, vocab, head.hidden, {},
                                            {.scale = {head.norm1.begin(), head.norm1.end()},
                                             .signs = {signs1.begin(), signs1.end()}});
    const auto xw = GLMessageEncodingState::xw();
    for (size_t c0 = 0, width = 4 * staged.cols; c0 < staged.rows; c0 += width)
        model.lm_head.push_back(gl_prepare_blocked_linear(ctx, head_chunk(ctx, staged, c0, std::min(width, staged.rows - c0)),
                                                          xw, xw, kGlLlamaBlocks, kBabies, false, false));
    if (sanitize) {
        const size_t tile = 2 * n * kGlLlamaBlocks, tiles = (vocab + tile - 1) / tile;
        if (2 * tiles != 64) fail("the next token takes 32 logit tiles");
        GLArgmax& next = model.prediction.emplace(
            gl_prepare_tournament(ctx, next_token_params(), 64, next_token_steps(n, phi), examples, kNextTokenLevel));
        next.last_row.emplace(gl_column_plaintext(ctx, [&](size_t x, size_t) { return x + 1 == n ? 1.0 : 0.0; }, 1));
        for (size_t part = 0; part < 2; ++part) {
            MyVector<MyVector<Complex>> pad(phi, MyVector<Complex>(n));
            for (size_t w = 0; w < phi; ++w)
                for (size_t y = 0; y < n; ++y)
                    if (const size_t id = (tiles - 1) * tile + 2 * n * (w / examples) + part * n + y;
                        id >= vocab || (id >= kGlLlamaBos && id != kGlLlamaEos))
                        pad[w][y] = -1.8 * kGlLlamaLogitBound;
            next.padding.push_back(gl_encode_column(ctx, pad, 0));
        }
        for (size_t h = 32; h >= 1; h /= 2) next.offsets.push_back(h > 1 ? h / 2 * tile : n);
        for (const auto& [x, w] : next_token_steps(n, phi))
            next.offsets.push_back(x ? size_t(x) : size_t(w) / examples * 2 * n);
    }
    for (GLPairedLinear& chunk : model.lm_head) chunk.p.clear(), chunk.q.clear();
    if (embeddings.empty()) return;
    const GLMatrix table = gl_stage_matrix(ctx, embeddings, vocab, embeddings.size() / vocab, {},
                                           {.signs = {signs1.begin(), signs1.end()}});
    const size_t width = 2 * n * kGlLlamaBlocks;
    const auto slice = [&](const GLMatrixView& v) { return gl_prepare_slice_linear(ctx, v, kGlLlamaBlocks, kDecodeBabies); };
    for (size_t c0 = 0; c0 < staged.rows; c0 += width) {
        const size_t out = std::min(width, staged.rows - c0);
        model.generation.head.push_back(slice(head_chunk(ctx, staged, c0, out)));
        GLMatrixView tokens{.matrix = gl_matrix_rows(ctx, table, c0, out), .in = std::vector<int32_t>(width, -1)};
        std::iota(tokens.in.begin(), tokens.in.begin() + std::ptrdiff_t(out), 0);
        model.generation.embedding.push_back(slice(tokens));
    }
    for (auto* chunks : {&model.generation.head, &model.generation.embedding})
        for (GLSliceLinear& chunk : *chunks) gl_stage(ctx, chunk.table, /*release=*/true);
}

GLCiphertext gl_llama_layer(GLContext& ctx, GLCiphertext h, GLModel& model, size_t i, bool keep_kv,
                            const GLObserver& observe) {
    GLLayer& layer = model.layers.at(i);
    const GLAttention& attention = layer.attention;
    const GLFeedForward& ffn = layer.ffn;
    const size_t a = layer.levels.attention;
    const auto stage = [&](const char* name, std::span<const GLCiphertext> tiles = {}) {
        if (observe) observe(name, tiles);
    };
    gl_drop_to(ctx, h, 1);

    std::vector<GLCiphertext> babies = gl_blocked_babies(
        ctx, normalized(ctx, h, layer.norm1, layer.bound1, a, observe, "attention RMSNorm"), attention.query[0]);
    stage("attention refresh", std::span(babies.data(), 1));
    GLCiphertext q = gl_blocked_linear_tile(ctx, babies, attention.query[0], 0);
    GLCiphertext k = gl_blocked_linear_tile(ctx, babies, attention.key[0], 0);
    GLCiphertext v = gl_blocked_linear_tile(ctx, babies, attention.value[0], 0);
    babies.clear();
    rope(ctx, q, *model.rope);
    rope(ctx, k, *model.rope);
    gl_add_plain_inplace(ctx, k, *attention.sink_key);
    gl_drop_to(ctx, v, a - 2);
    gl_conj_transpose_inplace(ctx, v);
    if (keep_kv) {
        GLCiphertext t = gl_clone(ctx, v);
        gl_mul_i_inplace(ctx, t);
        gl_add_inplace(ctx, t, k);
        gl_drop_to(ctx, t, a - 3);
        gl_offload(ctx, t);
        layer.kv.emplace(std::move(t));
    }
    stage("QKV projection and RoPE", std::span(&q, 1));
    std::vector<GLCiphertext> scores;
    {
        GLCiphertext s = gl_ccmm(ctx, q, k, /*consume=*/true);
        gl_mul_plain_inplace(ctx, s, *attention.mask);
        gl_add_plain_inplace(ctx, s, *attention.fill);
        gl_y_stc_inplace(ctx, s);
        auto [s0, s1] = gl_split_real(ctx, s, /*doubled=*/true);
        scores.push_back(std::move(s0));
        scores.push_back(std::move(s1));
    }
    stage("scores", scores);
    const GLSoftmax* configs[] = {&attention.softmax[0], &attention.softmax[0]};
    std::vector<GLSliceCiphertext> sink;
    gl_softmax_inplace(ctx, scores, configs, &sink);
    stage("softmax", scores);
    {
        GLCiphertext p = gl_merge_real(ctx, scores[0], scores[1]);
        GLCiphertext prefix =
            gl_merge_real(ctx, gl_broadcast_columns(ctx, sink[0]), gl_broadcast_columns(ctx, sink[1]));
        scores.clear();
        sink.clear();
        for (GLCiphertext* t : {&p, &prefix}) {
            gl_drop_to(ctx, *t, a - 1);
            gl_y_cts_inplace(ctx, *t);
        }
        gl_mul_plain_inplace(ctx, prefix, *attention.sink_value);
        GLCiphertext context = gl_ccmm(ctx, p, v, /*consume=*/true);
        gl_add_inplace(ctx, context, prefix);
        stage("attention context", std::span(&context, 1));
        babies = gl_blocked_babies(ctx, context, attention.output[0]);
    }
    GLCiphertext h1 = gl_blocked_linear_tile(ctx, babies, attention.output[0], 0);
    babies.clear();
    {
        const GLCiphertext input = std::move(h);
        gl_add_inplace(ctx, h1, input);
    }
    stage("attention residual", std::span(&h1, 1));

    babies = gl_blocked_babies(ctx, normalized(ctx, h1, layer.norm2, layer.bound2, layer.levels.ffn, observe, "FFN RMSNorm"),
                               ffn.gate);
    stage("FFN refresh");
    std::vector<GLCiphertext> silu;
    for (size_t t = 0; t < ffn.gate.out_tiles; ++t) {
        silu.push_back(gl_blocked_linear_tile(ctx, babies, ffn.gate, t));
        stage("FFN gate PCMM", std::span(&silu.back(), 1));
        // SiLU(g) = g/2 + its even part; the tile holds z = g / (2 r), so g/2 = r z.
        GLCiphertext linear = gl_clone(ctx, silu.back());
        gl_modswitch_inplace(ctx, linear, silu.back().level() - gl_polynomial_depth(ffn.activation) + 1);
        gl_mul_const_inplace(ctx, linear, ffn.activation.hi);
        gl_eval_poly_parts_inplace(ctx, silu.back(), ffn.activation);
        gl_add_inplace(ctx, silu.back(), linear);
        stage("FFN SiLU", std::span(&silu.back(), 1));
    }
    for (GLCiphertext& baby : babies) gl_drop_to(ctx, baby, silu[0].level() + 1);
    std::vector<GLPcmmAccumulator> down(ffn.down.blocks / ffn.down.babies);
    for (size_t t = 0; t < ffn.up.out_tiles; ++t) {
        auto [a0, a1] = [&] {
            const GLCiphertext s = std::move(silu[t]);
            return gl_split_real(ctx, s, /*doubled=*/true);
        }();
        GLCiphertext act[] = {std::move(a0), std::move(a1)};
        {
            auto [u0, u1] = [&] {
                const GLCiphertext up = gl_blocked_linear_tile(ctx, babies, ffn.up, t);
                stage("FFN up PCMM", std::span(&up, 1));
                return gl_split_real(ctx, up, /*doubled=*/true);
            }();
            gl_mul_inplace(ctx, act[0], u0, /*consume_rhs=*/true);
            gl_mul_inplace(ctx, act[1], u1, /*consume_rhs=*/true);
        }
        stage("FFN products", act);
        for (size_t part = 0; part < 2; ++part)
            gl_blocked_linear_accumulate(ctx, down, gl_blocked_babies(ctx, act[part], ffn.down), ffn.down, 0,
                                         2 * t + part);
        stage("FFN down PCMM");
    }
    babies.clear();
    GLCiphertext out = gl_blocked_linear_finish(ctx, down, ffn.down);
    gl_add_inplace(ctx, out, h1);
    stage("FFN residual", std::span(&out, 1));
    return out;
}

GLCiphertext gl_llama_final_norm(GLContext& ctx, GLCiphertext h, const GLModel& model) {
    gl_bootstrap_inplace(ctx, h, {.kind = GLBootstrapKind::EvalModComplex, .interval = {-model.bound, model.bound},
                                  .level = model.head_level});
    gl_layernorm_inplace(ctx, std::span(&h, 1), model.norm);
    return h;
}

void gl_llama_lm_head(GLContext& ctx, const GLCiphertext& x, GLModel& model, GLPairedLinear& allocation,
                      const std::function<void(GLCiphertext)>& tile) {
    std::vector<GLPairedLinear>& chunks = model.lm_head;
    const std::vector<GLCiphertext> babies = gl_blocked_babies(ctx, x, chunks.front());
    for (size_t c = 0; c < chunks.size(); ++c) {
        gl_stream_in(ctx, chunks[c], c ? chunks[c - 1] : allocation);
        for (size_t t = 0; t < chunks[c].out_tiles; ++t) tile(gl_blocked_linear_tile(ctx, babies, chunks[c], t));
    }
}

void gl_llama_last_row(GLContext& ctx, const GLCiphertext& tile, std::vector<GLSliceCiphertext>& scores,
                       const GLArgmax& next) {
    const size_t n = ctx.params().getN();
    std::vector<GLSliceCiphertext> rows;
    for (size_t j = 0; j < n; ++j) {
        rows.push_back(gl_extract_column(ctx, tile, n - 1 - j));
        gl_mul_plain_inplace(ctx, rows.back(), *next.last_row);
    }
    auto [re, im] = split_doubled(ctx, gl_pack_rows(ctx, std::move(rows)));
    scores.push_back(std::move(re));
    scores.push_back(std::move(im));
    if (scores.size() == next.slices)
        for (size_t part = 0; part < 2; ++part) gl_add_plain_inplace(ctx, scores[scores.size() - 2 + part], next.padding[part]);
}

std::vector<size_t> gl_llama_token_ids(GLContext& ctx, const GLSliceCiphertext& bits, const GLArgmax& next) {
    const MyVector<MyVector<Complex>> got = gl_decrypt(ctx, bits);
    const size_t examples = ctx.params().getPhi() / kGlLlamaBlocks;
    std::vector<size_t> ids(examples);
    for (size_t e = 0; e < examples; ++e)
        for (size_t r = 0, n = got[e].size(); r < next.offsets.size(); ++r)
            ids[e] += size_t(std::lround(got[e][(n - r) % n].real())) * next.offsets[r];
    return ids;
}

void gl_llama_set_position(GLContext& ctx, GLModel& model, size_t row) {
    const size_t n = ctx.params().getN(), position = n + 1 + row, level = kDecodeLinear - 1;
    if (row >= n) fail("at most n generated rows attend to each other");
    const double theta = model.generation.rope_theta;
    const auto angle = [&](size_t x) { return double(position) * std::pow(theta, -2.0 * double(x % (n / 2)) / double(n)); };
    model.generation.row = row;
    model.generation.rope.emplace(
        gl_column_plaintext(ctx, [&](size_t x, size_t) { return std::cos(angle(x)); }, level),
        gl_column_plaintext(ctx, [&](size_t x, size_t) { return (x < n / 2 ? -1.0 : 1.0) * std::sin(angle(x)); }, level));
}

GLSliceCiphertext gl_llama_decode_layer(GLContext& ctx, GLSliceCiphertext h, GLModel& model, size_t i,
                                        const GLObserver& observe) {
    GLLayer& layer = model.layers.at(i);
    auto& d = layer.decode;
    auto& g = model.generation;
    const size_t a = layer.levels.attention;
    if (!layer.kv || !d.sink_key || !g.rope || bool(layer.generated_kv) != (g.row > 0))
        fail("a generated row needs the prompt's keys and values, the slice layers and the rows before it");
    const auto stage = [&](const char* name) {
        if (observe) observe(("decode " + std::string(name)).c_str(), {});
    };
    const auto linear = [&](GLSliceProgram& program, std::span<const GLSliceCiphertext> x,
                            std::initializer_list<const GLSliceLinear*> layers) {
        return gl_run_slice_program(ctx, program, x, [&, layers](std::span<const GLSliceCiphertext> in) {
            const std::vector<GLSliceCiphertext> babies = gl_slice_babies(ctx, in, **layers.begin());
            std::vector<GLSliceCiphertext> out;
            for (const GLSliceLinear* l : layers)
                for (GLSliceCiphertext& y : gl_slice_linear(ctx, babies, *l)) out.push_back(std::move(y));
            return out;
        });
    };
    gl_drop_to(ctx, h, 1);

    std::vector<GLSliceCiphertext> qkv;
    {
        const GLSliceCiphertext x = normalized(ctx, h, layer.norm1, layer.bound1, kDecodeLinear);
        stage("attention RMSNorm");
        qkv = linear(g.qkv, std::span(&x, 1), {&d.q, &d.k, &d.v});
    }
    GLSliceCiphertext &q = qkv[0], &k = qkv[1], &v = qkv[2];
    rope(ctx, q, *g.rope);
    rope(ctx, k, *g.rope);
    gl_add_plain_inplace(ctx, k, *d.sink_key);
    gl_drop_to(ctx, v, a - 1);
    GLCiphertext generated = [&] {
        GLCiphertext key = gl_place_column(ctx, k, g.row), value = gl_place_column(ctx, v, g.row);
        gl_y_cts_inplace(ctx, key);
        gl_transpose_inplace(ctx, key);
        gl_y_cts_inplace(ctx, value);
        gl_mul_i_inplace(ctx, value);
        gl_add_inplace(ctx, key, value);
        gl_drop_to(ctx, key, a - 3);
        if (!layer.generated_kv) return key;
        GLCiphertext t = gl_clone(ctx, *layer.generated_kv);
        gl_add_inplace(ctx, t, key);
        return t;
    }();
    stage("QKV projection and RoPE");
    // Packed tiles T = K + i V^H: 2K = T + conj T, 2V^H = i (conj T - T).
    GLCiphertext prompt_tile = gl_clone(ctx, *layer.kv), prompt_conj = gl_conjugate(ctx, prompt_tile);
    GLCiphertext generated_conj = gl_conjugate(ctx, generated);
    const auto keys_of = [&](const GLCiphertext& t, const GLCiphertext& conj) {
        GLCiphertext keys = gl_clone(ctx, t);
        gl_add_inplace(ctx, keys, conj);
        return keys;
    };
    const auto values_of = [&](const GLCiphertext& t, GLCiphertext conj) {
        gl_sub_inplace(ctx, conj, t);
        gl_mul_i_inplace(ctx, conj);
        return conj;
    };
    const auto replicate = [&](const GLSliceCiphertext& s) {
        GLCiphertext t = gl_broadcast_columns(ctx, s);
        gl_y_cts_inplace(ctx, t);
        gl_transpose_inplace(ctx, t);
        return t;
    };
    const auto against = [&](const GLCiphertext& replicated, GLCiphertext cached) {
        GLCiphertext t = gl_clone(ctx, replicated);
        gl_mul_inplace(ctx, t, cached, /*consume_rhs=*/true);
        gl_y_stc_inplace(ctx, t);
        return gl_sum_columns(ctx, t);
    };
    std::vector<GLSliceCiphertext> y;
    {
        const GLCiphertext replicated = replicate(q);
        GLSliceCiphertext prompt = against(replicated, keys_of(prompt_tile, prompt_conj));
        GLSliceCiphertext own = against(replicated, keys_of(generated, generated_conj));
        gl_add_plain_inplace(ctx, own, gl_column_plaintext(ctx, [&](size_t x, size_t) {
            return x > g.row ? 0.5 * d.fill * Complex(1.0, 1.0) : Complex(0.0);
        }, own.level()));
        auto [p0, p1] = split_doubled(ctx, std::move(prompt));
        auto [o0, o1] = split_doubled(ctx, std::move(own));
        for (GLSliceCiphertext* part : {&p0, &o0, &p1, &o1}) y.push_back(std::move(*part));
    }
    stage("scores");
    const GLSoftmax* configs[] = {&d.softmax, &d.softmax};
    std::vector<GLSliceCiphertext> sink;
    gl_softmax_inplace(ctx, y, configs, &sink);
    stage("softmax");
    GLSliceCiphertext context = [&] {
        GLSliceCiphertext prompt = merge(ctx, y[0], y[2]), own = merge(ctx, y[1], y[3]);
        y.clear();
        gl_drop_to(ctx, prompt, a - 1), gl_drop_to(ctx, own, a - 1);
        GLSliceCiphertext c = against(replicate(prompt), values_of(prompt_tile, std::move(prompt_conj)));
        gl_add_inplace(ctx, c, against(replicate(own), values_of(generated, std::move(generated_conj))));
        return c;
    }();
    if (layer.generated_kv) gl_store(ctx, *layer.generated_kv, std::move(generated));
    else layer.generated_kv.emplace(std::move(generated));
    {
        GLSliceCiphertext prefix = merge(ctx, sink[0], sink[1]);
        gl_drop_to(ctx, prefix, a - 1);
        gl_mul_plain_inplace(ctx, prefix, *d.sink_value);
        gl_add_inplace(ctx, context, prefix);
    }
    gl_bootstrap_inplace(ctx, context, {.kind = GLBootstrapKind::EvalModComplex,
                                        .interval = {-2 * d.context, 2 * d.context}, .level = kDecodeOutput});
    stage("attention context");
    GLSliceCiphertext h1 = std::move(linear(g.o, std::span(&context, 1), {&d.o}).front());
    gl_add_inplace(ctx, h1, h);
    stage("attention residual");

    const GLPolynomial& silu = layer.ffn.activation;
    std::vector<GLSliceCiphertext> up, act;
    {
        const GLSliceCiphertext x =
            normalized(ctx, h1, layer.norm2, layer.bound2, layer.levels.ffn - gl_polynomial_depth(silu));
        stage("FFN RMSNorm");
        up = gl_run_slice_program(ctx, g.ffn, std::span(&x, 1), [&](std::span<const GLSliceCiphertext> in) {
            std::vector<GLSliceCiphertext> babies = gl_slice_babies(ctx, in, d.up), out = gl_slice_linear(ctx, babies, d.up);
            for (GLSliceCiphertext& baby : babies) gl_drop_to(ctx, baby, 2);
            for (GLSliceCiphertext& z : gl_slice_linear(ctx, babies, d.gate)) out.push_back(std::move(z));
            return out;
        });
    }
    for (size_t i = d.up.out_slices; i < up.size(); ++i) {
        GLSliceCiphertext& z = up[i];
        gl_bootstrap_inplace(ctx, z, {.kind = GLBootstrapKind::EvalModComplex, .interval = {-0.5, 0.5},
                                      .level = layer.levels.ffn - 1});
        auto [t0, t1] = split_doubled(ctx, std::move(z));
        for (GLSliceCiphertext* t : {&t0, &t1}) {
            GLSliceCiphertext even = gl_clone(ctx, *t);
            gl_eval_poly_inplace(ctx, even, silu, /*input_normalized=*/true);
            act.push_back(gl_clone(ctx, even));
            gl_add_inplace(ctx, act.back(), even);
            gl_drop_to(ctx, *t, act.back().level() + 1);
            gl_mul_const_inplace(ctx, *t, silu.hi);
            gl_add_inplace(ctx, act.back(), *t);
        }
    }
    up.erase(up.begin() + std::ptrdiff_t(d.up.out_slices), up.end());
    stage("FFN up, gate and SiLU");
    for (size_t o = 0; o < up.size(); ++o) {
        auto [u0, u1] = split_doubled(ctx, std::move(up[o]));
        gl_mul_inplace(ctx, act[2 * o], u0);
        gl_mul_inplace(ctx, act[2 * o + 1], u1);
    }
    stage("FFN products");
    GLSliceCiphertext out = std::move(linear(g.down, act, {&d.down}).front());
    gl_add_inplace(ctx, out, h1);
    stage("FFN residual");
    return out;
}

std::vector<GLSliceCiphertext> gl_llama_decode_scores(GLContext& ctx, GLSliceCiphertext h, GLModel& model,
                                                      GLSliceLinear& allocation) {
    auto& g = model.generation;
    gl_bootstrap_inplace(ctx, h, {.kind = GLBootstrapKind::EvalModComplex, .interval = {-model.bound, model.bound},
                                  .level = model.head_level});
    gl_layernorm_inplace(ctx, h, model.norm);
    const std::vector<GLSliceCiphertext> babies = gl_slice_babies(ctx, std::span(&h, 1), g.head.front());
    std::vector<GLSliceCiphertext> scores;
    for (size_t c = 0; c < g.head.size(); ++c) {
        gl_stream_in(ctx, g.head[c].table, c ? g.head[c - 1].table : allocation.table);
        auto [re, im] = split_doubled(ctx, std::move(gl_run_slice_program(
            ctx, g.head_chunk, c ? std::span<const GLSliceCiphertext>{} : std::span(babies),
            [&](std::span<const GLSliceCiphertext> in) { return gl_slice_linear(ctx, in, g.head[c]); }).front()));
        for (GLSliceCiphertext* part : {&re, &im}) {
            gl_drop_to(ctx, *part, 0);
            scores.push_back(std::move(*part));
        }
    }
    gl_stream_in(ctx, allocation.table, g.head.back().table);
    const GLArgmax& next = *model.prediction;
    if (scores.size() != next.slices) fail("the LM head's slices are not the tournament's");
    for (size_t part = 0; part < 2; ++part) gl_add_plain_inplace(ctx, scores[scores.size() - 2 + part], next.padding[part]);
    return scores;
}

GLSliceCiphertext gl_llama_decode_embed(GLContext& ctx, const GLSliceCiphertext& bits, GLModel& model,
                                        GLSliceLinear& allocation) {
    auto& g = model.generation;
    const GLArgmax& next = *model.prediction;
    const size_t n = ctx.params().getN(), phi = ctx.params().getPhi(), examples = phi / kGlLlamaBlocks;
    const size_t tile = 2 * n * kGlLlamaBlocks;
    GLSliceCiphertext all = gl_clone(ctx, bits);
    gl_modswitch_inplace(ctx, all, kNextTokenLevel);
    for (size_t s = examples; s < phi; s *= 2) {
        GLSliceCiphertext r = gl_clone(ctx, all);
        gl_rotate_w_inplace(ctx, r, int64_t(s));
        gl_add_inplace(ctx, all, r);
    }
    std::vector<GLSliceCiphertext> b;
    for (size_t r = 0; r < next.offsets.size(); ++r) {
        b.push_back(gl_clone(ctx, all));
        gl_mul_plain_inplace(ctx, b.back(), gl_column_plaintext(ctx, [&](size_t x, size_t) { return x == (n - r) % n ? 1.0 : 0.0; },
                                                                all.level()));
        gl_sum_rows(ctx, b.back());
    }
    const GLBootstrapRequest refresh{.kind = GLBootstrapKind::EvalModReal, .interval = next.params.bit_interval};
    for (size_t r = 0; r + 1 < b.size(); r += 2) gl_bootstrap_pair_inplace(ctx, b[r], b[r + 1], refresh);
    if (b.size() % 2) gl_bootstrap_inplace(ctx, b.back(), refresh);
    const auto complement = [&](const GLSliceCiphertext& x) {
        GLSliceCiphertext c = gl_clone(ctx, x);
        gl_mul_i_inplace(ctx, c);
        gl_mul_i_inplace(ctx, c);
        gl_add_const_inplace(ctx, c, 1.0);
        return c;
    };
    // (1 - P) + bit (2 P - 1): the bit where the pattern holds, else its complement.
    const auto factor = [&](GLSliceCiphertext x, auto pattern) {
        gl_mul_plain_inplace(ctx, x, gl_column_plaintext(ctx, [&](size_t i, size_t w) { return pattern(i, w) ? 1.0 : -1.0; }, x.level()));
        gl_add_plain_inplace(ctx, x, gl_column_plaintext(ctx, [&](size_t i, size_t w) { return pattern(i, w) ? 0.0 : 1.0; }, x.level()));
        return x;
    };
    const auto product = [&](std::vector<GLSliceCiphertext> f) {
        while (f.size() > 1) {
            std::vector<GLSliceCiphertext> next_level;
            for (size_t i = 0; i < f.size(); i += 2) {
                if (i + 1 < f.size()) gl_mul_inplace(ctx, f[i], f[i + 1]);
                next_level.push_back(std::move(f[i]));
            }
            f = std::move(next_level);
        }
        return std::move(f.front());
    };
    std::vector<GLSliceCiphertext> fy, fb;
    std::vector<std::array<GLSliceCiphertext, 2>> t;
    std::optional<GLSliceCiphertext> part;
    for (size_t r = next.offsets.size(); r-- > 0;) {
        const size_t o = next.offsets[r];
        if (o >= tile) t.push_back({complement(b[r]), std::move(b[r])});
        else if (o == n) part.emplace(std::move(b[r]));
        else if (o >= 2 * n) fb.push_back(factor(std::move(b[r]), [&](size_t, size_t w) { return (w / examples) & (o / (2 * n)); }));
        else fy.push_back(factor(std::move(b[r]), [&](size_t x, size_t) { return x & o; }));
    }
    if (t.size() != 5 || !part || fb.size() + fy.size() != 11) fail("the tournament's rounds are not the logit tiles'");
    b.clear();
    GLSliceCiphertext onehot = product(std::move(fy));
    gl_mul_inplace(ctx, onehot, product(std::move(fb)));
    {
        GLSliceCiphertext c = gl_clone(ctx, *part);
        gl_mul_i_inplace(ctx, c);
        gl_sub_inplace(ctx, c, *part);
        gl_add_const_inplace(ctx, c, 1.0);
        gl_mul_inplace(ctx, onehot, c);
    }
    const auto pair_table = [&](std::array<GLSliceCiphertext, 2>& lo, std::array<GLSliceCiphertext, 2>& hi) {
        std::vector<GLSliceCiphertext> v;
        for (size_t k = 0; k < 4; ++k) {
            v.push_back(gl_clone(ctx, lo[k & 1]));
            gl_mul_inplace(ctx, v.back(), hi[k >> 1]);
        }
        return v;
    };
    const std::vector<GLSliceCiphertext> low = pair_table(t[0], t[1]), mid = pair_table(t[2], t[3]);
    const std::array<GLSliceCiphertext, 2> top = std::move(t[4]);
    const auto selector = [&](size_t c) {
        GLSliceCiphertext s = gl_clone(ctx, low[c & 3]);
        gl_mul_inplace(ctx, s, mid[(c >> 2) & 3]);
        gl_mul_inplace(ctx, s, top[c >> 4]);
        return s;
    };
    t.clear();
    gl_drop_to(ctx, onehot, 3);
    const std::vector<GLSliceCiphertext> babies = gl_slice_babies(ctx, std::span(&onehot, 1), g.embedding.front());
    std::optional<GLSliceCiphertext> sum;
    for (size_t c = 0; c < g.embedding.size(); ++c) {
        gl_stream_in(ctx, g.embedding[c].table, c ? g.embedding[c - 1].table : allocation.table);
        GLSliceCiphertext y = std::move(gl_run_slice_program(
            ctx, g.embedding_chunk, c ? std::span<const GLSliceCiphertext>{} : std::span(babies),
            [&](std::span<const GLSliceCiphertext> in) { return gl_slice_linear(ctx, in, g.embedding[c]); }).front());
        gl_mul_inplace(ctx, y, selector(c));
        if (sum) gl_add_inplace(ctx, *sum, y);
        else sum.emplace(std::move(y));
    }
    gl_stream_in(ctx, allocation.table, g.embedding.back().table);
    gl_drop_to(ctx, *sum, 1);
    return std::move(*sum);
}
