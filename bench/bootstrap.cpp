// Usage: bench_bootstrap [n256|llama] [babies <B>] [real|complex|all] [xw|xyw|all] [level]
#include "gl/api/gl_api.hpp"
#include "operations/bootstrap/gl_device_evalmod_bootstrap_api.hpp"
#include "runtime/gl_device_benchmark.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace {

using Messages = MyVector<Matrix>;
double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

Messages message(const GLContext& ctx, uint64_t seed, bool imag) {
    const size_t n = ctx.params().getN();
    Messages m(ctx.params().getPhi(), Matrix(n, MyVector<Complex>(n)));
    const auto next = [&] {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return 2.0 * (static_cast<double>(seed >> 11) / static_cast<double>(1ULL << 53)) - 1.0;
    };
    for (auto& matrix : m)
        for (auto& row : matrix)
            for (auto& v : row) v = {next(), imag ? next() : 0.0};
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    const bool n256 = !args.empty() && args.front() == "n256";
    if (n256) args.erase(args.begin());
    const bool llama = !args.empty() && args.front() == "llama";
    if (llama) args.erase(args.begin());
    std::optional<size_t> babies;
    if (args.size() > 1 && args.front() == "babies") babies = std::stoul(args[1]), args.erase(args.begin(), args.begin() + 2);
    const auto arg = [&](size_t i) { return i < args.size() ? args[i] : std::string("all"); };
    const std::string kind = arg(0), encoding = arg(1);
    const std::optional<size_t> level = args.size() > 2 ? std::optional<size_t>(std::stoul(args[2])) : std::nullopt;
    cuda_gl::gl_device_benchmark_preheat();
    auto start = std::chrono::steady_clock::now();
    GLParamsRequest request{.n = n256 ? 256u : 128u, .p = n256 ? 127u : 257u, .mult_depth = llama ? 13u : 15u,
                            .log_scale = llama ? 38u : 35u, .bootstrap = true,
                            .requirements = {.bootstrap_levels = level ? std::vector<size_t>{*level} : std::vector<size_t>{}}};
    if (babies) request.bootstrap_shape.w_bsgs_babies = *babies;
    const GLParamsConfig config = gl_cuda_params(request);
    GLContext ctx(request);
    double q_bits = 0, p_bits = 0, p_min = 64;
    for (const uint64_t q : ctx.params().getModuli()) q_bits += std::log2(double(q));
    for (const uint64_t m : ctx.params().getKSAuxModuli()) p_bits += std::log2(double(m)), p_min = std::min(p_min, std::log2(double(m)));
    std::printf("[ CHAIN] Q %zu primes %.1f b | P %zu primes %.1f b (smallest %.2f b)\n", ctx.params().getModuli().size(),
                q_bits, ctx.params().getKSAuxModuli().size(), p_bits, p_min);
    {
        const GLLogicalLevel& app = ctx.schedule().at(ctx.schedule().application_top);
        const auto& q = ctx.params().getModuli();
        double bits = app.sprout_bits;
        for (size_t i = 0; i < config.level_q_counts.front(); ++i) bits += std::log2(double(q[i]));
        for (size_t i = ctx.schedule().at(0).q_count; i < app.q_count; ++i) bits += std::log2(double(q[i]));
        std::printf("[ CHAIN] post-bootstrap budget: q0 and %zu application levels, %.1f b\n",
                    ctx.schedule().application_top, bits);
    }
    const size_t top = level.value_or(ctx.schedule().application_top);
    const Messages complex = message(ctx, 0xbe5466cf34e90c6cULL, true), real = message(ctx, 0x452821e638d01377ULL, false);
    bool ok = true;
    const auto run = [&](const std::string& name, const GLCiphertext& source, const GLBootstrapRequest& request,
                         const Messages& expected) {
        GLCiphertext ct = gl_clone(ctx, source);
        std::vector<double> ms;
        std::array<std::vector<float>, 5> stages;
        (void)gl_memory_phase_report(ctx);
        for (int call = 0; call < 11; ++call) {
            ct = gl_clone(ctx, source);
            gl_synchronize(ctx);
            start = std::chrono::steady_clock::now();
            gl_bootstrap_inplace(ctx, ct, request);
            gl_synchronize(ctx);
            ms.push_back(ms_since(start));
            const auto stage = cuda_gl::gl_device_bootstrap_stage_ms();
            const double to_host = ms.back() / (stage[0] + stage[1] + stage[2] + stage[3] + stage[4]);
            for (size_t s = 0; call && s < stage.size(); ++s) stages[s].push_back(float(stage[s] * to_host));
        }
        const std::string memory = gl_memory_phase_report(ctx);
        ok &= ct.level() == top;
        const Messages out = gl_decrypt(ctx, ct);
        double max = 0.0, sum = 0.0;
        size_t count = 0;
        for (size_t w = 0; w < out.size(); ++w)
            for (size_t i = 0; i < out[w].size(); ++i)
                for (size_t j = 0; j < out[w][i].size(); ++j, ++count) {
                    const double e = std::norm(out[w][i][j] - expected[w][i][j]);
                    max = std::isfinite(e) ? std::max(max, e) : INFINITY;
                    sum += std::abs(out[w][i][j] - expected[w][i][j]);
                }
        max = std::sqrt(max);
        const double mean = sum / double(count);
        ok &= max <= 1.5e-2;
        const auto avg = [](const auto& v) { return std::accumulate(v.begin(), v.end(), 0.0) / double(v.size()); };
        std::printf("[ BOOT ] %-22s warm mean %8.1f ms | max %.3e (%.2f b) | mean %.3e (%.2f b)\n", name.c_str(),
                    std::accumulate(ms.begin() + 1, ms.end(), 0.0) / double(ms.size() - 1), max, -std::log2(max), mean, -std::log2(mean));
        std::printf("[ STAGE] %-22s StC %.1f | ScaleDown+D2S %.1f | ModRaise+CtS-X %.1f | CtS %.1f | Mod1 %.1f ms\n",
                    name.c_str(), avg(stages[0]), avg(stages[1]), avg(stages[2]), avg(stages[3]), avg(stages[4]));
        std::printf("[ MEM  ] %-22s %s\n", name.c_str(), memory.c_str());
    };
    const auto pick = [](const std::string& choice, const std::string& value) { return choice == "all" || choice == value; };
    for (const std::string k : {"real", "complex"})
        for (const std::string e : {"xw", "xyw"}) {
            if (!pick(kind, k) || !pick(encoding, e)) continue;
            const Messages& m = k == "real" ? real : complex;
            const GLCiphertext source =
                gl_encrypt(ctx, m, 0, e == "xw" ? GLMessageEncodingState::xw() : GLMessageEncodingState::xyw());
            run("full_" + k + "_" + e, source,
                {.kind = k == "real" ? GLBootstrapKind::EvalModReal : GLBootstrapKind::EvalModComplex, .level = level}, m);
        }
    std::printf("GPU BOOTSTRAP %s\n", ok ? "PASSED" : "FAILED");
    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
}
