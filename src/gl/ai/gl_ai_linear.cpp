#include "gl/ai/gl_ai_linear.hpp"

#include <optional>
#include <string>

namespace {

[[noreturn]] void fail(const char* message) { throw std::invalid_argument(std::string("gl_ai_linear: ") + message); }

size_t tile_count(size_t features, size_t n) { return (features + 2 * n - 1) / (2 * n); }

template <class F>
std::vector<MyVector<Complex>> real_imag_rows(size_t n, std::span<const double> values, F&& f) {
    std::vector<MyVector<Complex>> rows(tile_count(values.size(), n), MyVector<Complex>(n));
    for (size_t t = 0; t < rows.size(); ++t)
        for (size_t c = 0; c < n; ++c) {
            const size_t re = 2 * t * n + c, im = re + n;
            rows[t][c] = f(re < values.size() ? values[re] : 0.0, im < values.size() ? values[im] : 0.0);
        }
    return rows;
}

std::vector<GLIfftOperand> diagonal_operands(GLContext& ctx, const std::vector<MyVector<Complex>>& rows,
                                             GLMessageEncodingState input, GLMessageEncodingState output) {
    std::vector<GLIfftOperand> out;
    for (const auto& row : rows) {
        Matrix d(row.size(), MyVector<Complex>(row.size()));
        for (size_t c = 0; c < row.size(); ++c) d[c][c] = row[c];
        out.push_back(gl_ifft_encode(ctx, d, input, output));
    }
    return out;
}

}  // namespace

std::vector<MyVector<Matrix>> gl_pack_features(const GLContext& ctx, std::span<const double> values, size_t features,
                                               size_t blocks) {
    const size_t n = ctx.params().getN(), phi = ctx.params().getPhi(), examples = phi / blocks;
    if (values.size() != examples * n * features) fail("values are not E x n x features");
    const size_t tiles = (features + 2 * n * blocks - 1) / (2 * n * blocks);
    std::vector<MyVector<Matrix>> out(tiles, MyVector<Matrix>(phi, Matrix(n, MyVector<Complex>(n))));
    for (size_t t = 0; t < tiles; ++t)
        for (size_t s = 0; s < phi; ++s)
            for (size_t x = 0; x < n; ++x)
                for (size_t y = 0; y < n; ++y) {
                    const size_t re = 2 * n * (blocks * t + s / examples) + y, im = re + n;
                    const double* row = values.data() + ((s % examples) * n + x) * features;
                    out[t][s][x][y] = {re < features ? row[re] : 0.0, im < features ? row[im] : 0.0};
                }
    return out;
}

std::vector<double> gl_decrypt_features(GLContext& ctx, std::span<const GLCiphertext> encrypted, size_t features,
                                        size_t blocks) {
    const size_t n = ctx.params().getN(), phi = ctx.params().getPhi(), examples = phi / blocks;
    std::vector<MyVector<Matrix>> tiles;
    for (const GLCiphertext& t : encrypted) tiles.push_back(gl_decrypt(ctx, t));
    std::vector<double> values(examples * n * features);
    for (size_t e = 0; e < examples; ++e)
        for (size_t x = 0; x < n; ++x)
            for (size_t f = 0; f < features; ++f) {
                const size_t block = f / (2 * n);
                const Complex v = tiles.at(block / blocks)[(block % blocks) * examples + e][x][f % n];
                values[(e * n + x) * features + f] = (f / n) % 2 ? v.imag() : v.real();
            }
    return values;
}

const GLSliceCiphertext& gl_ones(GLContext& ctx, GLOnes& ones, size_t level) {
    if (const auto it = ones.find(level); it != ones.end()) return it->second;
    const size_t n = ctx.params().getN(), phi = ctx.params().getPhi();
    const MyVector<Matrix> m(phi, Matrix(n, MyVector<Complex>(n, Complex(1.0))));
    return ones.emplace(level, gl_extract_column(ctx, gl_encrypt(ctx, m, level, GLMessageEncodingState::xw()), 0))
        .first->second;
}

GLPairedScale gl_prepare_paired_scale(GLContext& ctx, std::span<const double> scale, GLMessageEncodingState input,
                                      GLMessageEncodingState output) {
    const size_t n = ctx.params().getN();
    bool shared = true;
    for (size_t f = 0; f < scale.size(); ++f) {
        const size_t partner = (f / n) % 2 ? f - n : f + n;
        if ((partner < scale.size() ? scale[partner] : 0.0) != scale[f]) shared = false;
    }
    GLPairedScale out{diagonal_operands(
        ctx, real_imag_rows(n, scale, [](double re, double im) { return Complex(0.5 * (re + im)); }), input, output)};
    if (!shared)
        out.v = diagonal_operands(
            ctx, real_imag_rows(n, scale, [](double re, double im) { return Complex(0.5 * (re - im)); }), input, output);
    return out;
}

void gl_paired_scale_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> acc,
                                std::span<const GLCiphertext> tiles, const GLPairedScale& scale) {
    if (tiles.size() != scale.u.size() || acc.size() != tiles.size()) fail("tile count");
    for (size_t t = 0; t < tiles.size(); ++t) {
        if (scale.v.empty()) {
            gl_pcmm_accumulate(ctx, acc[t], {{tiles[t], scale.u[t]}});
            continue;
        }
        const GLCiphertext conj = gl_conjugate(ctx, tiles[t]);
        gl_pcmm_accumulate(ctx, acc[t], {{tiles[t], scale.u[t]}, {conj, scale.v[t]}});
    }
}

GLPairedLinear gl_prepare_paired_linear(GLContext& ctx, std::span<const double> weight, size_t in_features,
                                        size_t out_features, std::span<const double> bias, size_t level,
                                        GLMessageEncodingState input, GLMessageEncodingState output,
                                        GLOnes* ones, bool conjugate_output) {
    const size_t n = ctx.params().getN();
    if (weight.size() != in_features * out_features || (!bias.empty() && bias.size() != out_features))
        fail("weight or bias shape");
    if (!bias.empty() && !ones) fail("a bias needs the ones cache");
    GLPairedLinear layer{.in_tiles = tile_count(in_features, n),
                         .out_tiles = tile_count(out_features, n),
                         .conjugate_output = conjugate_output};
    const auto w = [&](size_t r, size_t c) { return r < in_features && c < out_features ? weight[r * out_features + c] : 0.0; };
    std::vector<Matrix> ps, qs;
    for (size_t k = 0; k < layer.out_tiles; ++k)
        for (size_t j = 0; j < layer.in_tiles; ++j) {
            // A: real -> real, B: imag -> real, C: real -> imag, D: imag -> imag.
            Matrix& p = ps.emplace_back(n, MyVector<Complex>(n));
            Matrix& q = qs.emplace_back(n, MyVector<Complex>(n));
            for (size_t r = 0; r < n; ++r)
                for (size_t c = 0; c < n; ++c) {
                    const size_t out_re = 2 * k * n + c, in_re = 2 * j * n + r;
                    const double a = w(in_re, out_re), b = w(in_re + n, out_re);
                    const double cc = w(in_re, out_re + n), d = w(in_re + n, out_re + n);
                    p[r][c] = 0.5 * Complex(a + d, cc - b);
                    q[r][c] = 0.5 * (conjugate_output ? Complex(a - d, -cc - b) : Complex(a - d, cc + b));
                }
        }
    // Without imaginary outputs or inputs, Q is P.
    bool same = ps == qs;
    for (size_t f = 0; conjugate_output && f < bias.size(); ++f)
        if ((f / n) % 2 && bias[f] != 0.0) same = false;
    for (size_t i = 0; i < ps.size(); ++i) {
        layer.p.push_back(gl_ifft_encode(ctx, ps[i], input, output));
        if (!same) layer.q.push_back(gl_ifft_encode(ctx, qs[i], input, output));
    }
    if (bias.empty()) return layer;
    std::vector<double> half(bias.begin(), bias.end());
    if (same && conjugate_output) for (double& v : half) v *= 0.5;
    layer.ones = &gl_ones(ctx, *ones, level);
    for (const auto& row : real_imag_rows(n, half, [](double re, double im) { return Complex(re, im); })) {
        Matrix b(n, MyVector<Complex>(n));
        b[0] = row;
        layer.bias.push_back(gl_ifft_encode(ctx, b, GLMessageEncodingState::xw(), output));
    }
    return layer;
}

void gl_paired_bias_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> acc, const GLPairedLinear& layer,
                               size_t first) {
    if (layer.bias.empty()) return;
    const GLCiphertext ones = gl_broadcast_columns(ctx, *layer.ones);
    for (size_t k = 0; k < acc.size(); ++k) gl_pcmm_accumulate(ctx, acc[k], {{ones, layer.bias[first + k]}});
}

void gl_paired_linear_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> acc,
                                 std::span<const GLCiphertext> input, const GLPairedLinear& layer) {
    if (input.size() != layer.in_tiles || acc.size() != layer.out_tiles || layer.conjugate_output)
        fail("accumulates a paired layer's tiles");
    const bool folded = layer.q.empty();
    for (size_t j = 0; j < input.size(); ++j) {
        GLCiphertext conj = gl_conjugate(ctx, input[j]);
        if (folded) gl_add_inplace(ctx, conj, input[j]);
        for (size_t k = 0; k < layer.out_tiles; ++k) {
            std::vector<GLPcmmTerm> terms{{folded ? conj : input[j], layer.p[k * layer.in_tiles + j]}};
            if (!folded) terms.emplace_back(conj, layer.q[k * layer.in_tiles + j]);
            gl_pcmm_accumulate(ctx, acc[k], terms);
        }
    }
    gl_paired_bias_accumulate(ctx, acc, layer);
}

std::vector<GLCiphertext> gl_pcmm_finish_all(GLContext& ctx, std::span<GLPcmmAccumulator> acc) {
    std::vector<GLCiphertext> out;
    out.reserve(acc.size());
    for (auto& a : acc) out.push_back(gl_pcmm_finish(ctx, std::move(a)));
    return out;
}

GLCiphertext gl_paired_linear_tile(GLContext& ctx, std::span<const GLCiphertext> input, const GLPairedLinear& layer,
                                   size_t k) {
    if (input.size() != layer.in_tiles || k >= layer.out_tiles || !layer.conjugate_output) fail("tile count");
    const auto product = [&](const std::vector<GLIfftOperand>& op, bool bias) {
        GLPcmmAccumulator acc;
        std::vector<GLPcmmTerm> terms;
        for (size_t j = 0; j < layer.in_tiles; ++j) terms.emplace_back(input[j], op[k * layer.in_tiles + j]);
        gl_pcmm_accumulate(ctx, acc, terms);
        if (bias) gl_paired_bias_accumulate(ctx, std::span(&acc, 1), layer, k);
        return gl_pcmm_finish(ctx, std::move(acc));
    };
    GLCiphertext out = product(layer.p, true);
    GLCiphertext c = layer.q.empty() ? gl_clone(ctx, out) : product(layer.q, false);
    gl_conjugate_inplace(ctx, c);
    gl_add_inplace(ctx, out, c);
    return out;
}

GLPairedLinear gl_prepare_blocked_linear(GLContext& ctx, const GLMatrixView& w, GLMessageEncodingState input,
                                         GLMessageEncodingState output, size_t blocks, size_t babies, bool real_inputs,
                                         bool real_outputs) {
    const size_t n = ctx.params().getN(), in_width = real_inputs ? n : 2 * n;
    if (blocks < 2 || ctx.params().getPhi() % blocks || blocks % babies || (real_inputs && real_outputs))
        fail("blocks divide phi, babies divide blocks");
    GLPairedLinear layer{.in_tiles = (w.inputs() + in_width * blocks - 1) / (in_width * blocks),
                         .out_tiles = (w.outputs() + 2 * n * blocks - 1) / (2 * n * blocks),
                         .blocks = blocks, .babies = babies, .real_inputs = real_inputs, .real_outputs = real_outputs,
                         .source = w, .input = input, .output = output};
    gl_stream_in(ctx, layer, layer);
    return layer;
}

void gl_stream_in(GLContext& ctx, GLPairedLinear& next, GLPairedLinear& previous) {
    previous.p.clear(), previous.q.clear();
    gl_prepare_blocks(ctx, next.source, next.blocks, next.babies, next.in_tiles, next.out_tiles, next.real_inputs,
                      next.real_outputs, next.input, next.output, next.p, next.q);
}

std::vector<int64_t> gl_blocked_linear_rotations(size_t phi, size_t blocks, size_t babies) {
    std::vector<int64_t> steps;
    for (size_t a = 1; a < babies; ++a) steps.push_back(int64_t(a * phi / blocks));
    for (size_t g = 1; g < blocks / babies; ++g) steps.push_back(int64_t(g * babies * phi / blocks));
    return steps;
}

std::vector<GLCiphertext> gl_blocked_babies(GLContext& ctx, const GLCiphertext& tile, const GLPairedLinear& layer) {
    const int64_t step = int64_t(ctx.params().getPhi() / layer.blocks);
    std::vector<GLCiphertext> babies;
    for (size_t a = 0; a < layer.babies; ++a) {
        babies.push_back(gl_clone(ctx, tile));
        if (a) gl_rotate_w_inplace(ctx, babies.back(), int64_t(a) * step);
    }
    if (!layer.real_inputs && !layer.real_outputs)
        for (size_t a = 0; a < layer.babies; ++a) babies.push_back(gl_conjugate(ctx, babies[a]));
    return babies;
}

namespace {

std::vector<GLPcmmTerm> giant_terms(std::span<const GLCiphertext> babies, const GLPairedLinear& layer, size_t k,
                                    size_t j, size_t g) {
    if (babies.size() < layer.babies * (layer.q.empty() ? 1 : 2) || k >= layer.out_tiles || j >= layer.in_tiles)
        fail("babies or tile index");
    const size_t base = ((k * layer.in_tiles + j) * (layer.blocks / layer.babies) + g) * layer.babies;
    std::vector<GLPcmmTerm> terms;
    for (size_t a = 0; a < layer.babies; ++a) {
        terms.emplace_back(babies[a], layer.p[base + a]);
        if (!layer.q.empty()) terms.emplace_back(babies[layer.babies + a], layer.q[base + a]);
    }
    return terms;
}

void add_giant(GLContext& ctx, std::optional<GLCiphertext>& out, GLPcmmAccumulator&& acc, const GLPairedLinear& layer,
               size_t g) {
    GLCiphertext part = gl_pcmm_finish(ctx, std::move(acc));
    if (g) gl_rotate_w_inplace(ctx, part, int64_t(g * layer.babies * ctx.params().getPhi() / layer.blocks));
    if (out) gl_add_inplace(ctx, *out, part);
    else out.emplace(std::move(part));
}

GLCiphertext finish_real(GLContext& ctx, GLCiphertext out, const GLPairedLinear& layer) {
    if (layer.real_outputs) gl_add_inplace(ctx, out, gl_conjugate(ctx, out));
    return out;
}

}  // namespace

void gl_blocked_linear_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> giants,
                                  std::span<const GLCiphertext> babies, const GLPairedLinear& layer, size_t k,
                                  size_t j) {
    if (giants.size() != layer.blocks / layer.babies) fail("giant count");
    for (size_t g = 0; g < giants.size(); ++g) gl_pcmm_accumulate(ctx, giants[g], giant_terms(babies, layer, k, j, g));
}

GLCiphertext gl_blocked_linear_finish(GLContext& ctx, std::span<GLPcmmAccumulator> giants,
                                      const GLPairedLinear& layer) {
    std::optional<GLCiphertext> out;
    for (size_t g = 0; g < giants.size(); ++g) add_giant(ctx, out, std::move(giants[g]), layer, g);
    return finish_real(ctx, std::move(*out), layer);
}

GLCiphertext gl_blocked_linear_tile(GLContext& ctx, std::span<const GLCiphertext> babies,
                                    const GLPairedLinear& layer, size_t k) {
    if (layer.in_tiles != 1) fail("a one-tile input");
    std::optional<GLCiphertext> out;
    for (size_t g = 0; g < layer.blocks / layer.babies; ++g) {
        GLPcmmAccumulator acc;
        gl_pcmm_accumulate(ctx, acc, giant_terms(babies, layer, k, 0, g));
        add_giant(ctx, out, std::move(acc), layer, g);
    }
    return finish_real(ctx, std::move(*out), layer);
}

void gl_slice_linear_requirements(GLRequirements& req, size_t phi, size_t blocks, size_t babies, size_t level) {
    gl_require_rotation(req.x_rotations, req.x_rotation_levels, 1, level);
    gl_require_rotation(req.x_rotations, req.x_rotation_levels, int64_t(babies), level - 1);
    gl_require_rotation(req.w_rotations, req.w_rotation_levels, int64_t(phi / blocks), level - 1);
    req.conjugation_level = std::max(req.conjugation_level.value_or(0), level);
}

GLSliceLinear gl_prepare_slice_linear(GLContext& ctx, const GLMatrixView& w, size_t blocks, size_t babies,
                                      bool real_inputs) {
    const size_t n = ctx.params().getN(), in_per = (real_inputs ? 1 : 2) * n * blocks, out_per = 2 * n * blocks;
    GLSliceLinear layer{.in_slices = (w.inputs() + in_per - 1) / in_per,
                        .out_slices = (w.outputs() + out_per - 1) / out_per,
                        .babies = babies,
                        .blocks = blocks,
                        .real_inputs = real_inputs};
    layer.table = gl_prepare_columns(ctx, w, blocks, babies, layer.in_slices, layer.out_slices, real_inputs);
    return layer;
}

std::vector<GLSliceCiphertext> gl_slice_babies(GLContext& ctx, std::span<const GLSliceCiphertext> x,
                                               const GLSliceLinear& layer) {
    if (x.size() != layer.in_slices) fail("one slice per input slice");
    std::vector<GLSliceCiphertext> babies;
    for (const GLSliceCiphertext& z : x)
        for (size_t part = 0; part < (layer.real_inputs ? 1u : 2u); ++part) {
            babies.push_back(gl_clone(ctx, z));
            if (part) gl_conjugate_inplace(ctx, babies.back());
            for (size_t r = 1; r < layer.babies; ++r) {
                babies.push_back(gl_clone(ctx, babies.back()));
                gl_rotate_x_inplace(ctx, babies.back(), 1);
            }
        }
    return babies;
}

std::vector<GLSliceCiphertext> gl_slice_linear(GLContext& ctx, std::span<const GLSliceCiphertext> babies,
                                               const GLSliceLinear& layer) {
    const size_t n = ctx.params().getN(), examples = ctx.params().getPhi() / layer.blocks, b = layer.babies;
    if (babies.size() != layer.in_slices * (layer.real_inputs ? 1 : 2) * b) fail("the babies are not the layer's");
    std::vector<const GLSliceCiphertext*> sources;
    for (const GLSliceCiphertext& s : babies) sources.push_back(&s);
    const size_t gxs = n / b, giants = layer.blocks * gxs, per_giant = sources.size();
    std::vector<GLSliceCiphertext> out;
    for (size_t o = 0; o < layer.out_slices; ++o) {
        std::optional<GLSliceCiphertext> outer, inner;
        for (size_t g = giants; g-- > 0;) {
            GLSliceCiphertext part = gl_columns_dot(ctx, layer.table, (o * giants + g) * per_giant, sources);
            if (inner) {
                gl_rotate_x_inplace(ctx, *inner, int64_t(b));
                gl_add_inplace(ctx, *inner, part);
            } else {
                inner.emplace(std::move(part));
            }
            if (g % gxs) continue;
            if (outer) {
                gl_rotate_w_inplace(ctx, *outer, int64_t(examples));
                gl_add_inplace(ctx, *outer, *inner);
            } else {
                outer.emplace(std::move(*inner));
            }
            inner.reset();
        }
        out.push_back(std::move(*outer));
    }
    return out;
}

std::vector<GLSliceCiphertext> gl_run_slice_program(GLContext& ctx, GLSliceProgram& program,
                                                    std::span<const GLSliceCiphertext> x, const GLSliceBody& body) {
    if (!program.program) {
        std::vector<GLSliceCiphertext> out = body(x);
        for (const GLSliceCiphertext& s : x) program.inputs.push_back(gl_clone(ctx, s));
        program.program = gl_capture(ctx, [&] { program.outputs = body(program.inputs); });
        return out;
    }
    if (!x.empty() && x.size() != program.inputs.size()) fail("a program takes its own number of inputs");
    for (size_t i = 0; i < x.size(); ++i) gl_copy_inplace(ctx, program.inputs[i], x[i]);
    gl_replay(ctx, program.program);
    std::vector<GLSliceCiphertext> out;
    for (const GLSliceCiphertext& s : program.outputs) out.push_back(gl_clone(ctx, s));
    return out;
}

GLSliceCiphertext gl_pack_rows(GLContext& ctx, std::vector<GLSliceCiphertext> slices) {
    for (int64_t step = 1; slices.size() > 1; step *= 2) {
        std::vector<GLSliceCiphertext> next;
        for (size_t i = 0; i < slices.size(); i += 2) {
            if (i + 1 < slices.size()) {
                gl_rotate_x_inplace(ctx, slices[i + 1], step);
                gl_add_inplace(ctx, slices[i], slices[i + 1]);
            }
            next.push_back(std::move(slices[i]));
        }
        slices = std::move(next);
    }
    return std::move(slices.front());
}

