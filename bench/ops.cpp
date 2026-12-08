// Warm latency of each front-API op, timed as CUDA graph replays, and of the bootstrap. Usage: bench_ops [n256]
#include "gl/api/gl_api.hpp"
#include "operations/bootstrap/gl_device_evalmod_bootstrap_api.hpp"
#include "runtime/gl_device_benchmark.hpp"

#include <cuda_profiler_api.h>

#include <chrono>
#include <cstdio>
#include <optional>
#include <random>
#include <string>

int main(int argc, char** argv) {
    const bool n256 = argc > 1 && std::string(argv[1]) == "n256";
    GLParamsRequest request{.n = n256 ? 256u : 128u, .p = n256 ? 127u : 257u, .mult_depth = 15, .bootstrap = true};
    const size_t level = gl_application_top(request) - 1;
    request.requirements.conj_transposes = {level};
    request.requirements.ccmm = {{level, level - 1}};
    GLContext ctx(request);
    const size_t n = ctx.params().getN(), phi = ctx.params().getPhi(), q = ctx.schedule().at(level).q_count;
    std::mt19937_64 gen(42);
    std::uniform_real_distribution<double> unit(-0.5, 0.5);
    MyVector<Matrix> m(phi, Matrix(n, MyVector<Complex>(n)));
    for (auto& matrix : m)
        for (auto& row : matrix)
            for (auto& v : row) v = Complex(unit(gen), unit(gen));
    const GLCiphertext xw = gl_encrypt(ctx, m, level, GLMessageEncodingState::xw()),
                       xyw = gl_encrypt(ctx, m, level, GLMessageEncodingState::xyw()),
                       fresh = gl_encrypt(ctx, m, 0, GLMessageEncodingState::xw());
    GLCiphertext rhs = gl_clone(ctx, xw), rhs_xyw = gl_clone(ctx, xyw);
    const GLPlaintext pt = gl_encode(ctx, m, level, GLMessageEncodingState::xw());
    const GLIfftOperand operand = gl_ifft_encode(ctx, m);
    cuda_gl::gl_device_benchmark_preheat();
    std::printf("n %zu, phi %zu | %-26s %7s %11s %14s\n", n, phi, "Primitive", "Q limbs", "Total (ms)", "Per unit (ms)");
    const auto row = [&](const char* name, size_t limbs, size_t units, const char* unit, const GLCiphertext& input,
                         auto&& op, bool graph = true) {
        // A primitive: two eager calls, the second one profiled by Nsight Compute. The bootstrap: the mean of 10 after one.
        double mean = 0;
        for (int call = 0; call < (graph ? 2 : 11); ++call) {
            GLCiphertext ct = gl_clone(ctx, input);
            gl_synchronize(ctx);
            if (graph && call) cudaProfilerStart();
            const auto start = std::chrono::steady_clock::now();
            op(ct);
            gl_synchronize(ctx);
            if (graph && call) cudaProfilerStop();
            if (call) mean += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 10;
        }
        // A primitive's time: replays of the clone and the op, less those of the clone alone.
        cuda_gl::GLGraph whole, copy;
        std::optional<GLCiphertext> out, copied;
        if (graph)
            mean = cuda_gl::gl_device_benchmark_replay_ms(whole, [&] {
                       GLCiphertext ct = gl_clone(ctx, input);
                       op(ct);
                       out.emplace(std::move(ct));
                   }) -
                   cuda_gl::gl_device_benchmark_replay_ms(copy, [&] { copied.emplace(gl_clone(ctx, input)); });
        std::printf("%-40s %7zu %11.2f %9.3f/%s\n", name, limbs, mean, mean / double(units), unit);
    };
    row("HMult + relin + rescale", q, n, "slice", xw, [&](GLCiphertext& ct) { gl_mul_inplace(ctx, ct, rhs); });
    row("PMult + rescale", q, n, "slice", xw, [&](GLCiphertext& ct) { gl_mul_plain_inplace(ctx, ct, pt); });
    row("PCMM + rescale", q, phi, "matrix", xyw, [&](GLCiphertext& ct) { ct = gl_pcmm(ctx, std::move(ct), operand); });
    row("CCMM + relin + rescale", q, phi, "matrix", xyw, [&](GLCiphertext& ct) { ct = gl_ccmm(ctx, ct, rhs_xyw); });
    row("Conjugate transpose", q, phi, "matrix", xyw, [&](GLCiphertext& ct) { gl_conj_transpose_inplace(ctx, ct); });
    row("Full bootstrap (complex xw)", ctx.schedule().at(0).q_count, n, "slice", fresh,
        [&](GLCiphertext& ct) { gl_bootstrap_inplace(ctx, ct); }, false);
    const auto s = cuda_gl::gl_device_bootstrap_stage_ms();
    std::printf("Bootstrap stages (last call, ms): StC %.1f | ScaleDown %.1f | CtS %.1f | EvalMod %.1f\n", s[0], s[1],
                s[2] + s[3], s[4]);
    std::printf("%s\n", gl_memory_report(ctx).c_str());
}
