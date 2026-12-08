// Usage: bench_llama [sanitize | generate [tokens]] [layers <count>]
#include "eval.hpp"
#include "gl/ai/llama3-8b/gl_llama.hpp"
#include "runtime/gl_device_benchmark.hpp"

#include <cblas.h>
#include <malloc.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

struct Run {
    size_t layers = 0, vocab = 0;
    bool sanitize = false, generate = false;
    std::vector<GLLayerCalibration> calibration;
    GLLayerWeights weights, head;
    std::vector<GLLlamaFixture> fixtures;
    GLModel model;
    std::optional<GLCiphertext> input;
};

void prepare(GLContext& ctx, Run& run, double keys_s, double load_s) {
    const auto dir = gl_llama_model_dir();
    const size_t count = run.layers, f = run.weights.hidden;
    const GLLayerCalibration* head = run.calibration.size() > count ? &run.calibration.back() : nullptr;
    const std::vector<GLLayerCalibration>& cal = run.calibration;
    for (size_t l = 0; l < count; ++l) run.fixtures.push_back(gl_load_llama_fixture(dir, l));
    const size_t examples = ctx.params().getPhi() / kGlLlamaBlocks, tokens = run.fixtures[0].tokens;
    if (run.fixtures[0].batch != examples) throw std::runtime_error("the fixture must hold one batch of 16 inputs");
    if (run.generate && !head) throw std::runtime_error("generation runs every layer");

    auto start = GLClock::now();
    std::vector<double> x(run.fixtures[0].input.begin(), run.fixtures[0].input.end());
    gl_rotate_rows(x, f, cal[0].signs1, false);
    run.input.emplace(gl_encrypt(ctx, gl_pack_features(ctx, x, f, kGlLlamaBlocks).front(), 1,
                                 GLMessageEncodingState::xw(), /*upload=*/false));
    MyVector<double> table;
    if (run.generate) table = gl_load_llama_embeddings(dir);
    const double encrypt_s = gl_ms_since(start) / 1e3;

    double prepare_s = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (i) {
            start = GLClock::now();
            run.weights = gl_load_llama_layer(dir, i);
            load_s += gl_ms_since(start) / 1e3;
        }
        start = GLClock::now();
        const std::vector<double> prefix(run.fixtures[i].prefix.begin(), run.fixtures[i].prefix.end());
        run.model.layers.push_back(gl_prepare_llama_layer(ctx, run.weights, cal[i], prefix, run.generate));
        if (count > 1 || run.generate) gl_llama_stage(ctx, run.model.layers.back(), /*release=*/i + 1 < count);
        gl_synchronize(ctx);
        prepare_s += gl_ms_since(start) / 1e3;
    }
    if (head) {
        start = GLClock::now();
        run.head = gl_load_llama_head(dir);
        load_s += gl_ms_since(start) / 1e3;
        start = GLClock::now();
        gl_prepare_llama_head(ctx, run.model, run.head, *head, cal[count - 1].signs1, run.sanitize, table);
        gl_synchronize(ctx);
        prepare_s += gl_ms_since(start) / 1e3;
    }
    gl_prepare_llama_rope(ctx, run.model, run.weights);
    run.vocab = head ? run.head.w_up.size() / f : 0;
    if (run.generate) {
        table = MyVector<double>();
        GLLayerWeights& w = run.weights;
        for (auto* m : {&w.wq, &w.wk, &w.wv, &w.wo, &w.w_gate, &w.w_up, &w.w_down}) *m = MyVector<double>();
        for (GLLlamaFixture& fixture : run.fixtures)
            for (auto* v : {&fixture.input, &fixture.context, &fixture.attention_residual}) *v = {};
    }
    malloc_trim(0);
    std::printf("Llama-3-8B layers 0 to %zu | %zu inputs x %zu positions | top %zu, scale %zu bits\n"
                "client setup %.1f s: context with every secret and key-switching key %.1f s, input encryption "
                "%.1f s\nserver setup %.1f s: weights loaded %.1f s, folded, encoded and staged %.1f s\n",
                count - 1, examples, tokens, ctx.schedule().application_top,
                gl_llama_params(cal, count, run.sanitize).log_scale, keys_s + encrypt_s, keys_s, encrypt_s,
                load_s + prepare_s, load_s, prepare_s);
    std::printf("%-26s %12s %10s %10s %14s\n", "Stage", "Latency ms", "Max bits", "Mean bits", "GPU peak GB*");
    std::fflush(stdout);
}

void check(GLContext& ctx, Run& run, size_t new_tokens) {
    const auto dir = gl_llama_model_dir();
    const size_t count = run.layers, f = run.weights.hidden, tokens = run.fixtures[0].tokens, vocab = run.vocab;
    const size_t examples = ctx.params().getPhi() / kGlLlamaBlocks;
    const bool head = run.calibration.size() > count, sanitize = run.sanitize, generate = run.generate;
    const std::vector<GLLayerCalibration>& cal = run.calibration;
    GLModel& model = run.model;
    struct Check {
        size_t layer;
        const char* stage;
        const std::vector<float>& want;
        size_t width;
        const std::vector<double>& signs;
        std::vector<double> got = {}, expected = {};
    };
    std::vector<Check> checks;
    for (size_t i = 0; i < (generate ? 0 : count); ++i) {
        checks.push_back({i, "attention context", run.fixtures[i].context, run.weights.head_dim, cal[i].signs2});
        checks.push_back({i, "attention residual", run.fixtures[i].attention_residual, f, cal[i].signs1});
        checks.push_back({i, "FFN residual", run.fixtures[i].output, f, cal[i].signs1});
    }
    std::vector<double> normalized;
    std::vector<float> final_want;
    if (head) {
        const std::vector<float>& h = run.fixtures.back().output;
        normalized.resize(h.size());
        for (size_t r = 0; r < h.size(); r += f) {
            double ms = 0.0;
            for (size_t i = r; i < r + f; ++i) ms += double(h[i]) * h[i] / double(f);
            for (size_t i = r; i < r + f; ++i) normalized[i] = h[i] / std::sqrt(ms + run.weights.epsilon);
        }
        final_want.assign(normalized.begin(), normalized.end());
        checks.push_back({count - 1, "final RMSNorm", final_want, f, cal[count - 1].signs1});
    }
    const auto decrypt = [&](std::span<const GLCiphertext> tiles, const Check& check) {
        std::vector<double> v = gl_decrypt_features(ctx, tiles, f, kGlLlamaBlocks);
        gl_rotate_rows(v, check.width, check.signs, true);
        return v;
    };
    size_t current = 0;
    GLStageMeter meter(ctx);
    const auto observe = [&](const char* stage, std::span<const GLCiphertext> tiles) {
        meter.lap(ctx);
        for (auto& c : checks)
            if (!tiles.empty() && c.layer == current && std::string(stage) == c.stage) {
                c.got = decrypt(tiles, c);
                c.expected.assign(c.want.begin(), c.want.end());
            }
        meter.resume();
    };
    // Before the flood every bit must be 0 or 1: a near tie leaves a fraction the flood cannot hide.
    double unclean = 0.0;
    const GLArgmaxObserver on_slice = [&](const char* stage, const GLSliceCiphertext& s) {
        observe(stage, {});
        if (std::string(stage) != "cleaning") return;
        meter.lap(ctx);
        for (const auto& column : gl_decrypt(ctx, s))
            for (const Complex& v : column)
                unclean = std::max({unclean, std::abs(v.real() - std::round(v.real())), std::abs(v.imag())});
        meter.resume();
    };
    std::vector<GLCiphertext> logits;
    std::optional<std::pair<GLSliceCiphertext, double>> token;
    std::optional<GLSliceCiphertext> refreshed, row;
    std::vector<size_t> first;
    std::vector<double> pass_ms;
    gl_upload(ctx, *run.input);
    observe("input upload", {});
    for (size_t pass = 0; pass < (generate ? new_tokens : 1); ++pass) {
        const auto pass_start = GLClock::now();
        const double checks_before = meter.checks_ms;
        std::vector<GLSliceCiphertext> scores;
        std::vector<GLLayer>& layers = model.layers;
        if (!pass) {
            GLCiphertext h = std::move(*run.input);
            for (current = 0; current < count; ++current) {
                if (count > 1) {
                    gl_llama_stream_in(ctx, layers[current], layers[(current + count - 1) % count]);
                    gl_llama_prefetch(ctx, layers[(current + 1) % count]);
                    observe("weights streamed in", {});
                }
                h = gl_llama_layer(ctx, std::move(h), model, current, generate, observe);
            }
            current = count - 1;
            if (head) {
                h = gl_llama_final_norm(ctx, std::move(h), model);
                observe("final RMSNorm", std::span(&h, 1));
                GLPairedLinear& allocation = layers[current].ffn.gate;
                if (sanitize) {
                    gl_llama_lm_head(ctx, h, model, allocation,
                                     [&](GLCiphertext tile) { gl_llama_last_row(ctx, tile, scores, *model.prediction); });
                    gl_stream_in(ctx, allocation, model.lm_head.back());
                    observe("LM head and last rows", {});
                } else {
                    gl_llama_lm_head(ctx, h, model, allocation,
                                     [&](GLCiphertext tile) { logits.push_back(std::move(tile)); });
                    observe("LM head", logits);
                }
            }
            if (generate) {
                gl_release_programs(ctx);
                for (GLLayer& layer : layers) gl_llama_drop_prompt_tables(layer);
                model.lm_head.clear();
            }
        } else {
            gl_llama_set_position(ctx, model, pass - 1);
            GLSliceCiphertext h = std::move(*row);
            for (current = 0; current < count; ++current) {
                if (count > 1) {
                    gl_llama_stream_in(ctx, layers[current], layers[(current + count - 1) % count], /*decode=*/true);
                    observe("weights streamed in", {});
                }
                if (count > 1) gl_llama_prefetch(ctx, layers[(current + 1) % count], /*kv=*/true);
                h = gl_llama_decode_layer(ctx, std::move(h), model, current, observe);
                gl_offload(ctx, *layers[current].generated_kv);
            }
            current = count - 1;
            scores = gl_llama_decode_scores(ctx, std::move(h), model, layers[current].decode.q);
            observe("final RMSNorm and LM head", {});
        }
        if (scores.empty()) continue;
        on_slice("last rows", scores.front());
        token = gl_private_tournament(ctx, std::move(scores), *model.prediction, on_slice, generate ? &refreshed : nullptr);
        observe("next token", {});
        if (!pass) meter.lap(ctx), first = gl_llama_token_ids(ctx, token->first, *model.prediction), meter.resume();
        if (!generate) continue;
        if (pass + 1 < new_tokens) {
            row.emplace(gl_llama_decode_embed(ctx, *refreshed, model, layers[count - 1].decode.q));
            observe("next token's embedding", {});
        }
        gl_synchronize(ctx);
        pass_ms.push_back(gl_ms_since(pass_start) - (meter.checks_ms - checks_before));
    }
    meter.lap(ctx);
    const double total_ms = meter.total_ms(), total_peak = meter.peak;
    for (const auto& c : checks) gl_report("L" + std::to_string(c.layer) + " " + c.stage, c.got, c.expected, 0.0, total_peak);
    if (generate) {
        const double decode_ms = std::accumulate(pass_ms.begin() + 1, pass_ms.end(), 0.0) / double(new_tokens - 1);
        if (new_tokens > 1)
            std::printf("Generation of %zu tokens: prompt pass %.1f s, then %.1f s per decode pass (%.2f s per token "
                        "per input)\n", new_tokens, pass_ms[0] / 1e3, decode_ms / 1e3, decode_ms / 1e3 / double(examples));
    }
    if (!logits.empty() || !first.empty()) {
        const size_t rows = normalized.size() / f;
        const size_t padded = logits.size() * 2 * ctx.params().getN() * kGlLlamaBlocks;
        std::vector<double> got(rows * vocab), want(rows * vocab), scaled(rows * f);
        if (!logits.empty()) {
            const std::vector<double> all_logits = gl_decrypt_features(ctx, logits, padded, kGlLlamaBlocks);
            for (size_t r = 0; r < rows; ++r) std::copy_n(all_logits.begin() + r * padded, vocab, got.begin() + r * vocab);
        }
        for (size_t i = 0; i < scaled.size(); ++i)
            scaled[i] = gl_fp16(float(normalized[i]) * float(run.head.norm1[i % f]));
#pragma omp parallel for schedule(dynamic)
        for (size_t c0 = 0; c0 < vocab; c0 += 4096)
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, int(rows), int(std::min<size_t>(4096, vocab - c0)),
                        int(f), 1.0, scaled.data(), int(f), run.head.w_up.data() + c0 * f, int(f), 0.0,
                        want.data() + c0, int(vocab));
        if (!first.empty()) {
            size_t right = 0;
            for (size_t e = 0; e < first.size(); ++e) {
                const double* w = want.data() + (e * tokens + tokens - 1) * vocab;
                right += first[e] == size_t(std::max_element(w, w + vocab) - w);
            }
            std::printf("Sanitized next tokens after the prompt: %zu of %zu match the FP16 argmax\n", right, first.size());
        }
        if (!logits.empty()) {
            const std::vector<uint32_t>& ids = run.fixtures.back().token_ids;
            double nll_got = 0.0, nll_want = 0.0;
            size_t predictions = 0;
#pragma omp parallel for reduction(+ : nll_got, nll_want, predictions)
            for (size_t r = 0; r < rows; ++r) {
                if (r % tokens + 1 == tokens) continue;
                const auto nll = [&](const double* l) {
                    const double top = *std::max_element(l, l + vocab);
                    double sum = 0.0;
                    for (size_t v = 0; v < vocab; ++v) sum += std::exp(l[v] - top);
                    return top + std::log(sum) - l[ids[r + 1]];
                };
                nll_got += nll(got.data() + r * vocab);
                nll_want += nll(want.data() + r * vocab);
                predictions += 1;
            }
            std::printf("Perplexity over %zu next tokens: decrypted logits %.4f, FP16 model %.4f\n", predictions,
                        std::exp(nll_got / double(predictions)), std::exp(nll_want / double(predictions)));
        }
    }
    if (token)
        std::printf("Cleaned bits before the flood: largest distance from 0 or 1 is 2^%.1f%s\n", std::log2(unclean),
                    unclean > 0x1p-30 ? " (a near tie: not hidden by the flood)" : "");
    std::printf("Evaluation of %zu layers for %zu inputs: %.1f ms; per input: %.1f ms; GPU peak %.2f GB*\n", count,
                examples, total_ms, total_ms / double(examples), total_peak);
    std::puts("Bits = -log2(max/mean absolute error) vs the FP16 model, all private rows, rotations undone.\n"
              "* GPU usage sampled every 5 ms; not a minimum-VRAM test. Evaluation excludes setup and checks.");
}

}  // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    Run run{.layers = 32};
    size_t tokens = 128;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "sanitize") run.sanitize = true;
        else if (a == "generate") {
            run.sanitize = run.generate = true;
            if (i + 1 < argc && std::isdigit(static_cast<unsigned char>(argv[i + 1][0]))) tokens = std::stoul(argv[++i]);
        }
        else if (a == "layers" && i + 1 < argc) run.layers = std::stoul(argv[++i]);
        else throw std::invalid_argument("usage: bench_llama [sanitize | generate [tokens]] [layers <count>]");
    }
    if (tokens < 1 || tokens > 128) throw std::invalid_argument("generate 1 to 128 tokens");
    const auto dir = gl_llama_model_dir();
    run.calibration = gl_load_llama_calibration(dir, run.layers, run.sanitize);
    const GLLayerCalibration* head = run.calibration.size() > run.layers ? &run.calibration.back() : nullptr;
    auto start = GLClock::now();
    run.weights = gl_load_llama_layer(dir, 0);
    const double load_s = gl_ms_since(start) / 1e3;
    GLParamsRequest request = gl_llama_params(run.calibration, run.layers, run.sanitize);
    const size_t top = gl_application_top(request);
    request.requirements = gl_llama_requirements(top, run.weights, std::span(run.calibration).first(run.layers),
                                                 request.p - 1, head, run.sanitize, run.generate);
    start = GLClock::now();
    GLContext ctx(request);
    prepare(ctx, run, gl_ms_since(start) / 1e3, load_s);
    cuda_gl::gl_device_benchmark_preheat();
    check(ctx, run, tokens);
    return 0;
} catch (const std::exception& e) {
    std::printf("[ FAIL ] %s\n", e.what());
    return 1;
}
