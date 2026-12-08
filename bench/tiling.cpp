// Slice tiling ablation: HMult + relin + rescale on tiles of k Y slices, timed as CUDA graph replays.
#include "gl/parameters/gl_device_parameter_generation.hpp"
#include "operations/arith/gl_device_product.hpp"
#include "operations/core/gl_device_api.hpp"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

using namespace cuda_gl;

static MyVector<Matrix> random_complex_matrix(std::size_t batch_size, std::size_t n, std::uint64_t seed) {
    const auto sample = [&](std::uint64_t index) {
        std::uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (index + 1);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return 0.5 * (static_cast<double>(z >> 11) * 0x1p-52 - 1.0);
    };
    MyVector<Matrix> batch(batch_size, Matrix(n, MyVector<Complex>(n)));
    #pragma omp parallel for collapse(2) schedule(static)
    for (std::size_t w = 0; w < batch_size; ++w)
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                const std::uint64_t index = 2 * ((w * n + i) * n + j);
                batch[w][i][j] = {sample(index), sample(index + 1)};
            }
    return batch;
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bool ok = true;
    for (const size_t level : {5, 15, 18})
        for (const size_t k : {1, 2, 4, 128}) {
            GLDeviceContext ctx(gl_cuda_params({.mult_depth = 15, .bootstrap = true, .requirements = {.conjugation = false},
                                                .prepared_level = level, .product_tile_extent = k}));
            const auto layout = gl_device_bts16_layout_of(ctx.desc());
            const std::vector<size_t> counts(layout.level_q_counts.begin() + kGlBts16ApplicationFloorLogicalLevel,
                                             layout.level_q_counts.end());
            const std::vector<uint8_t> sprouts(layout.level_sprout_bits.begin() + kGlBts16ApplicationFloorLogicalLevel,
                                               layout.level_sprout_bits.end());
            const size_t l = std::find(counts.begin(), counts.end(), level + 1) - counts.begin();
            if (l == 0 || l >= counts.size()) throw std::invalid_argument("bench_tiling: not an application level");
            const auto plan = gl_device_make_mod1_rescale_plan(ctx, {counts[l - 1], counts[l]}, {sprouts[l - 1], sprouts[l]},
                                                               static_cast<size_t>(ctx.desc().log_scale));
            const long double scale = gl_device_scale_table(ctx.desc(), ctx.q_moduli(), counts, sprouts, 0).scales[l];
            const size_t n = ctx.n();
            const MyVector<Matrix> a = random_complex_matrix(ctx.phi(), n, 8), b = random_complex_matrix(ctx.phi(), n, 9);
            const GLDeviceCiphertext lhs = ctx.encrypt_u32(a, level, GLMessageEncodingState::xw(), 1, std::nullopt, scale),
                                     rhs = ctx.encrypt_u32(b, level, GLMessageEncodingState::xw(), 2, std::nullopt, scale);
            {  // eager warm-up
                GLDeviceCiphertext ct = gl_device_clone(ctx, lhs), r = gl_device_clone(ctx, rhs);
                gl_device_product(ctx, ct, ct, r, plan.step(1));
                GL_CUDA_CHECK(cudaDeviceSynchronize());
            }
            // Replays of the clones and the product, less those of the clones alone; out is the last product.
            GLGraph whole, copy;
            GLDeviceCiphertext out, copied;
            const double ms = gl_device_benchmark_replay_ms(whole, [&] {
                                  GLDeviceCiphertext ct = gl_device_clone(ctx, lhs), r = gl_device_clone(ctx, rhs);
                                  gl_device_product(ctx, ct, ct, r, plan.step(1));
                                  out = std::move(ct);
                              }) -
                              gl_device_benchmark_replay_ms(copy, [&] {
                                  GLDeviceCiphertext ct = gl_device_clone(ctx, lhs), r = gl_device_clone(ctx, rhs);
                                  copied = std::move(ct);
                              });
            const MyVector<Matrix> got = ctx.decrypt(out);
            double max = 0.0, sum = 0.0;
            for (size_t w = 0; w < got.size(); ++w)
                for (size_t i = 0; i < n; ++i)
                    for (size_t j = 0; j < n; ++j) {
                        const double e = std::abs(got[w][i][j] - a[w][i][j] * b[w][i][j]);
                        max = std::isfinite(e) ? std::max(max, e) : INFINITY;
                        sum += e;
                    }
            const double mean = sum / double(got.size() * n * n);
            ok &= max <= 2e-3;
            std::printf("level %zu (%zu Q limbs), k = %zu: %.2f ms | max %.3e (%.2f b) | mean %.3e (%.2f b)\n", level,
                        level + 1, k, ms, max, -std::log2(max), mean, -std::log2(mean));
        }
    std::fflush(stdout);
    _exit(ok ? EXIT_SUCCESS : EXIT_FAILURE);
}
