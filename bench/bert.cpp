// Usage: bench_bert [large] [n256] [e2e|breakdown|split|layer <k>] [unsanitized] [scale <bits>] [<dir>]
#include "eval.hpp"
#include "gl/ai/bert/gl_bert.hpp"
#include "runtime/gl_device_benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>

namespace {

constexpr size_t T = GLBertFixture::tokens;

std::vector<double> decrypt(GLContext& ctx, std::span<const GLCiphertext> tiles, size_t f, double factor) {
    const size_t n = ctx.params().getN(), phi = ctx.params().getPhi();
    const std::vector<double> all = gl_decrypt_features(ctx, tiles, f);
    std::vector<double> v(phi * T * f);
    for (size_t i = 0; i < v.size(); ++i) v[i] = all[(i / (T * f) * n + i / f % T) * f + i % f] * factor;
    return v;
}
std::vector<double> scaled(const GLContext& ctx, const std::vector<float>& v, size_t f, double factor) {
    std::vector<double> out(ctx.params().getPhi() * T * f);
    for (size_t i = 0; i < out.size(); ++i) out[i] = v[i] * factor;
    return out;
}
std::vector<double> affine(std::vector<double> z, std::span<const double> gamma, std::span<const double> beta) {
    for (size_t i = 0; i < z.size(); ++i) z[i] = z[i] * gamma[i % gamma.size()] + beta[i % gamma.size()];
    return z;
}

std::vector<GLCiphertext> encrypt_input(GLContext& ctx, const GLBertFixture& fixture,
                                        std::span<const GLLayerWeights> weights, size_t layer, size_t level) {
    const size_t n = ctx.params().getN(), phi = ctx.params().getPhi(), f = weights.front().hidden;
    const std::vector<float>& b = fixture.boundaries.front();
    const GLLayerWeights& w = weights[layer ? layer - 1 : 0];
    std::vector<double> x(b.begin(), b.end());
    for (size_t k = 0; layer && k < x.size(); ++k) x[k] = (b[k] - w.norm2_bias[k % f]) / w.norm2[k % f];
    std::vector<double> rows(phi * n * f);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = x[(i / (n * f) * T + std::min(i / f % n, T - 1)) * f + i % f];
    std::vector<GLCiphertext> input;
    for (const auto& tile : gl_pack_features(ctx, rows, f))
        input.push_back(gl_encrypt(ctx, tile, level, GLMessageEncodingState::xw()));
    return input;
}

void check_layer(GLContext& ctx, const GLLayer& prepared, std::vector<GLCiphertext> input,
                 const GLBertFixture& fixture, std::span<const GLLayerWeights> weights,
                 const GLLayerCalibration& c, size_t layer) {
    const GLLayerWeights& w = weights[layer];
    const size_t f = w.hidden;
    const double d1 = prepared.norm1.input_divisor(), d2 = prepared.norm2.input_divisor();
    GLStageMeter meter(ctx);
    const auto observe = [&](const char* stage, std::span<const GLCiphertext> tiles) {
        if (tiles.empty()) return;
        const auto [ms, memory] = meter.lap(ctx);
        const std::string s = stage;
        if (s == "attention residual")
            gl_report("Attention", decrypt(ctx, tiles, f, d1), scaled(ctx, fixture.checkpoints[0], f, f), ms, memory);
        else if (s == "attention LayerNorm")
            gl_report("LayerNorm 1", affine(decrypt(ctx, tiles, f, 1.0), w.norm1, w.norm1_bias),
                      affine(scaled(ctx, fixture.checkpoints[1], f, c.bound1), w.norm1, w.norm1_bias), ms, memory);
        else
            gl_report("FFN + GELU", decrypt(ctx, tiles, f, d2), scaled(ctx, fixture.checkpoints[3], f, f), ms, memory);
        meter.resume();
    };
    const std::vector<GLCiphertext> z = gl_bert_layer(ctx, std::move(input), prepared, observe);
    const auto [final_ms, memory] = meter.lap(ctx);
    const double layer_ms = meter.total_ms();
    gl_report("LayerNorm 2", affine(decrypt(ctx, z, f, 1.0), w.norm2, w.norm2_bias),
              scaled(ctx, fixture.boundaries[1], f, 1.0), final_ms, memory);
    std::printf("%-22s %12.1f %10s %10s %14.2f\n", "Total", layer_ms, "", "", meter.peak);
    std::puts("Bits = -log2(max/mean absolute error). * GPU usage sampled every 5 ms; not a minimum-VRAM test.\n"
              "Latency excludes setup and accuracy checks; LayerNorm includes refreshes, FFN includes projections and "
              "residual.");
}

std::pair<size_t, size_t> check_model(GLContext& ctx, const GLModel& model, std::vector<GLCiphertext> input,
                                     const GLBertFixture& fixture, bool breakdown) {
    const size_t phi = ctx.params().getPhi(), C = GLBertFixture::classes;
    GLStageMeter meter(ctx);
    std::vector<std::pair<std::string, double>> stages;
    double boot_ms = 0, boot_seen = 0, carried = 0, unclean = 0;
    const auto add_stage = [&](const std::string& name) {
        const double ms = meter.lap(ctx).first + carried - (boot_ms - boot_seen);
        meter.resume();
        boot_seen = boot_ms, carried = 0;
        const auto it = std::find_if(stages.begin(), stages.end(), [&](const auto& s) { return s.first == name; });
        (it == stages.end() ? stages.emplace_back(name, 0.0) : *it).second += ms;
    };
    const auto mark = [&](const char* stage, std::span<const GLCiphertext>) {
        static const std::map<std::string, std::string> outer{{"attention residual", "output projection"},
            {"attention LayerNorm", "LayerNorm 1"}, {"FFN residual", "FC2"}, {"layer output", "LayerNorm 2"}};
        const auto it = outer.find(stage);
        add_stage(it == outer.end() ? stage : it->second);
    };
    // Before the flood every bit must be 0 or 1: a near tie leaves a fraction the flood cannot hide.
    const auto cleaned = [&](const char* stage, const GLSliceCiphertext& s) {
        if (std::string(stage) != "cleaning") return;
        carried += meter.lap(ctx).first;
        for (const auto& column : gl_decrypt(ctx, s))
            for (const Complex& v : column)
                unclean = std::max({unclean, std::abs(v.real() - std::round(v.real())), std::abs(v.imag())});
        meter.resume();
    };
    if (breakdown) ctx.bootstrap_ms = &boot_ms;
    const GLCiphertext logits = gl_bert_infer(ctx, std::move(input), model, breakdown ? GLObserver(mark) : GLObserver{});
    if (breakdown) add_stage("pooler + classifier"), ctx.bootstrap_ms = nullptr;
    std::optional<GLSliceCiphertext> bits;
    if (model.prediction) bits.emplace(gl_bert_predict(ctx, logits, model, cleaned).first);
    if (breakdown && model.prediction) add_stage("sanitized prediction");
    meter.lap(ctx);
    const double inference_ms = meter.total_ms(), total_peak = meter.peak;

    const MyVector<Matrix> out = gl_decrypt(ctx, logits);
    std::vector<double> got, d(phi);
    for (size_t s = 0; s < phi; ++s) {
        got.push_back(out[s][0][0].real());
        d[s] = double(fixture.logits[s * C + 1]) - double(fixture.logits[s * C]);
    }
    gl_report("Full BERT, prediction", got, d, inference_ms, total_peak);
    const auto decrypt_start = GLClock::now();
    const MyVector<MyVector<Complex>> client = bits ? gl_decrypt(ctx, *bits) : MyVector<MyVector<Complex>>{};
    if (bits) std::printf("Client decryption of the sanitized slice: %.1f ms\n", gl_ms_since(decrypt_start));
    size_t agree = 0, correct = 0, inputs = 0;
    for (size_t s = 0; s < phi; ++s) {
        if (fixture.labels[s] >= C) continue;
        ++inputs;
        const uint32_t bit = bits ? static_cast<uint32_t>(std::lround(client[s][0].real())) : got[s] > 0;
        agree += bit == fixture.predictions[s];
        correct += bit == fixture.labels[s];
    }
    if (breakdown) {
        stages.emplace_back("bootstraps", boot_ms);
        std::printf("Operation breakdown (%zu layers, bootstraps apart):\n", model.layers.size());
        double sum = 0;
        for (const auto& [name, ms] : stages) {
            std::printf("  %-22s %11.1f ms %9.2f ms per input\n", name.c_str(), ms, ms / double(phi));
            sum += ms;
        }
        std::printf("  %-22s %11.1f ms %9.2f ms per input\n", "total", sum, sum / double(phi));
    }
    if (bits)
        std::printf("Cleaned bits before the flood: largest distance from 0 or 1 is 2^%.1f%s\n", std::log2(unclean),
                    unclean > 0x1p-30 ? " (a near tie: not hidden by the flood)" : "");
    std::printf("%s: PyTorch prediction agreement %zu/%zu; encrypted SST-2 accuracy %zu/%zu\n",
                bits ? "Sanitized prediction bits" : "Signs of the decrypted d", agree, inputs, correct, inputs);
    std::puts("Bits = -log2(max/mean absolute error); the row above: the logit difference d. * GPU usage sampled every 5 ms;"
              " not a minimum-VRAM test.\nLatency excludes setup and accuracy checks.");
    return {agree, correct};
}

}  // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bool large = false, n256 = false, sanitize = true;
    std::string mode = "e2e";
    size_t first = 0, scale = 35;
    std::filesystem::path dir;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "large") large = true;
        else if (a == "n256") n256 = true;
        else if (a == "unsanitized") sanitize = false;
        else if (a == "e2e" || a == "breakdown" || a == "split") mode = a;
        else if (a == "layer" && i + 1 < argc) mode = a, first = std::stoul(argv[++i]);
        else if (a == "scale" && i + 1 < argc) scale = std::stoul(argv[++i]);
        else if (a.find('/') != std::string::npos) dir = a;
        else throw std::invalid_argument("usage: bench_bert [large] [n256] [e2e|breakdown|split|layer <k>] "
                                         "[unsanitized] [scale <bits>] [<model dir>]");
    }
    if (dir.empty()) dir = gl_bert_model_dir(large);
    const bool layer = mode == "layer";
    const GLBertFixture fixture = gl_load_bert_fixture(dir, first);
    const std::vector<GLLayerWeights> weights = gl_load_bert_weights(dir);
    const std::vector<GLLayerCalibration> cal = gl_load_bert_calibration(dir);
    GLParamsRequest request = gl_bert_params(scale);
    if (n256) request.n = 256, request.p = 127;
    const size_t top = gl_application_top(request);
    request.requirements = layer ? gl_bert_requirements(top, std::span(&cal[first], 1))
                                 : gl_bert_model_requirements(top, weights, cal, sanitize);
    auto start = GLClock::now();
    GLContext ctx(request);
    const double context_ms = gl_ms_since(start);
    if (ctx.schedule().application_top != top) throw std::runtime_error("the planned application top differs");
    const std::span<const size_t> valid = std::span(fixture.valid).first(ctx.params().getPhi());
    std::printf("BERT %s | batch %zu | scale %zu bits\n%-22s %12s %10s %10s %14s\n",
                layer ? ("layer " + std::to_string(first)).c_str() : "full model", valid.size(), scale, "Stage",
                "Latency ms", "Max bits", "Mean bits", "GPU peak GB*");
    if (layer) {
        GLOnes ones;
        const auto owed = [&](const MyVector<double>& v) { return first ? std::span<const double>(v) : std::span<const double>{}; };
        const GLLayerWeights& before = weights[first ? first - 1 : 0];
        const GLLayer prepared = gl_prepare_bert_layer(ctx, ones, weights[first], cal[first], gl_bert_levels(top, cal[first]),
                                                       owed(before.norm2), owed(before.norm2_bias), valid);
        std::vector<GLCiphertext> input = encrypt_input(ctx, fixture, weights, first, prepared.levels.attention);
        cuda_gl::gl_device_benchmark_preheat();
        check_layer(ctx, prepared, std::move(input), fixture, weights, cal[first], first);
        return 0;
    }
    if (mode == "split") {
        size_t inputs = 0, agree = 0, correct = 0, plain = 0;
        for (size_t part = 0; part < 8; ++part) {
            const GLBertFixture fx = gl_load_bert_fixture(dir, 0, "bert_test_layer0_sst2_part" + std::to_string(part) + "_fp32.bin");
            const std::span<const size_t> v = std::span(fx.valid).first(ctx.params().getPhi());
            const GLModel model = gl_prepare_bert_model(ctx, weights, cal, v, sanitize);
            std::vector<GLCiphertext> input = encrypt_input(ctx, fx, weights, 0, model.layers.front().levels.attention);
            cuda_gl::gl_device_benchmark_preheat();
            const auto [a, c] = check_model(ctx, model, std::move(input), fx, false);
            agree += a, correct += c;
            for (size_t s = 0; s < v.size(); ++s)
                if (fx.labels[s] < GLBertFixture::classes) ++inputs, plain += fx.predictions[s] == fx.labels[s];
        }
        std::printf("Test split: %zu sentences; encrypted accuracy %zu/%zu (%.2f%%), plaintext accuracy %zu/%zu "
                    "(%.2f%%), agreement %zu/%zu\n", inputs, correct, inputs, 100.0 * double(correct) / double(inputs),
                    plain, inputs, 100.0 * double(plain) / double(inputs), agree, inputs);
        return agree == inputs ? 0 : 1;
    }
    start = GLClock::now();
    const GLModel model = gl_prepare_bert_model(ctx, weights, cal, valid, sanitize);
    const double prepare_ms = gl_ms_since(start);
    start = GLClock::now();
    std::vector<GLCiphertext> input = encrypt_input(ctx, fixture, weights, 0, model.layers.front().levels.attention);
    std::printf("Setup: context and keys %.1f s, model preparation %.1f s, input encryption %.1f s (%zu tiles at level "
                "%zu, %zu Q units)\n%s\n", context_ms / 1e3, prepare_ms / 1e3, gl_ms_since(start) / 1e3, input.size(),
                input.front().level(), ctx.schedule().at(input.front().level()).q_count, gl_memory_report(ctx).c_str());
    cuda_gl::gl_device_benchmark_preheat();
    const bool agreed = check_model(ctx, model, std::move(input), fixture, mode == "breakdown").first == valid.size();
    return agreed || scale < 35 ? 0 : 1;  // below 2^35 without grafting the result breaks, as Table 13 shows
} catch (const std::exception& e) {
    std::printf("[ FAIL ] %s\n", e.what());
    return 1;
}
