#include "runtime/gl_device_require.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include <cuda_runtime_api.h>
#include "runtime/gl_device_array.hpp"

#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "math/ntt/gl_ntt_x_slice.cuh"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"
#include "math/ntt/gl_moddown_output.cuh"

namespace cuda_gl {
namespace {

constexpr int kMaxSlicePlanesPerLaunch = 512;

template <int N>
constexpr int kXLines = N == 128 ? 8 : 14;
template <int N>
constexpr int kXLanes = N / 16;

// MODE 0: one plane per block column; 1 resplits (re, im), 2 stores the ModDown finish, 3 also splits the conjugate.
template <int N, bool INVERSE, int MODE, int LINES = kXLines<N>, int PAIRS = kGlXPairMaxPairs,
          bool ADD_OLD = true>
__global__ __launch_bounds__(kXLanes<N> * LINES * (MODE ? 2 : 1))
void gl_ntt_x_kernel(
    __grid_constant__ const GLArray<std::conditional_t<MODE == 0, GLPlaneRef, GLXPair>,
                                    MODE == 0 ? kMaxSlicePlanesPerLaunch : PAIRS> batch,
    const GLLimbTables* __restrict__ limbs) {
    GL_GRID_DEPENDENCY_WAIT();
    constexpr int G = kXLanes<N>, E = N / G;
    static_assert(E * G == N, "tile must partition exactly");
    static_assert(E >= G,
                  "consecutive-E family must contain every k < G butterfly");
    static_assert(MODE == 0 || !INVERSE, "the pair arms are forward transforms");
    static_assert(G * LINES % 32 == 0, "lines fill whole warps");
    constexpr int kSharedStride = N + G;

    __shared__ int32_t tiles[MODE ? 2 : 1][LINES][kSharedStride];
    // Unsigned shifts and masks: signed division costs registers on sm_80.
    const unsigned part = MODE ? threadIdx.x / (G * LINES) : 0u;
    const unsigned local = threadIdx.x - part * (G * LINES);
    const int line = static_cast<int>(local / G);
    const int grp = static_cast<int>(local % G);
    const int w = static_cast<int>(blockIdx.x) * LINES + line;
    const auto d = batch[blockIdx.y];
    int32_t* const tile = tiles[part][line];
    int32_t v[E];

    if constexpr (MODE == 0) {
        const GLLimbTables* __restrict__ lt = limbs + d.limb;
        const int32_t q = lt->smod.q;
        const uint32_t q_inv = lt->smod.q_inv;
        const GLXTables& xt = (d.part == 0) ? lt->x_plus : lt->x_minus;
        int32_t* __restrict__ base = d.ptr + static_cast<size_t>(w) * N;
        const int32_t* __restrict__ input =
            (d.input != nullptr ? d.input : d.ptr) + static_cast<size_t>(w) * N;

        if constexpr (!INVERSE) {
#pragma unroll
            for (int t = 0; t < E; ++t) {
                v[t] = __ldcs(input + grp + G * t);
            }
            gl_x_fwd_line<N, G>(tile, grp, xt.fwd, q, q_inv, v);
#pragma unroll
            for (int t = 0; t < E; ++t)
                base[grp + G * t] = cnorm(v[t], q);
        } else {
#pragma unroll
            for (int t = 0; t < E; ++t) {
                v[t] = __ldcs(input + grp + G * t);
            }
            gl_x_inv_line<N, G>(tile, grp, xt, q, q_inv, v);
#pragma unroll
            for (int t = 0; t < E; ++t) base[grp + G * t] = v[t];
        }
    } else if constexpr (MODE == 1) {
        const GLModUpDst dd = d.dst[d.target];
        const GLLimbTables* __restrict__ lt = limbs + dd.limb;
        const int32_t q = lt->smod.q;
        const uint32_t q_inv = lt->smod.q_inv;
        const size_t base = static_cast<size_t>(w) * N;
        const int32_t* const input = part == 0 ? d.re : d.im;
#pragma unroll
        for (int t = 0; t < E; ++t) {
            const int32_t value = __ldcs(input + base + grp + G * t);
            tile[grp + G * t] = part == 0 ? value : smul(value, dd.i_root, q, q_inv);
        }
        __syncthreads();
        const int32_t* const other = tiles[part ^ 1u][line];
#pragma unroll
        for (int t = 0; t < E; ++t) {
            // X butterflies accept the full signed interval (-q, q).
            v[t] = part == 0 ? tile[grp + G * t] + other[grp + G * t] : other[grp + G * t] - tile[grp + G * t];
        }
        __syncthreads();
        const GLXTables& xt = part == 0 ? lt->x_plus : lt->x_minus;
        gl_x_fwd_line<N, G>(tile, grp, xt.fwd, q, q_inv, v);
        // Both halves read their inputs (the barrier above) before the in-place stores.
        int32_t* const output = part == 0 ? d.re : d.im;
#pragma unroll
        for (int t = 0; t < E; ++t) output[base + grp + G * t] = cnorm(v[t], q);
    } else {
        const GLLimbTables* __restrict__ lt = limbs + d.limb;
        const int32_t q = lt->smod.q;
        const uint32_t q_inv = lt->smod.q_inv;
        const size_t base = static_cast<size_t>(w) * N;
        const int32_t* const conv = part == 0 ? d.re : d.im;
        const int32_t* const acc = part == 0 ? d.acc_u : d.acc_v;
        int32_t* const output = part == 0 ? d.out_u : d.out_v;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            v[e] = __ldcs(conv + base + grp + G * e);
        }
        const GLXTables& xt = part == 0 ? lt->x_plus : lt->x_minus;
        gl_x_fwd_line<N, G>(tile, grp, xt.fwd, q, q_inv, v);
        if constexpr (MODE == 3) {
            const auto* store = part == 0 ? d.output_u : d.output_v;
            const GLModDownOutput routed = store ? *store : GLModDownOutput{};
            const size_t y_offset = store ? static_cast<size_t>(*routed.y_index) * routed.slice_elems : 0;
#pragma unroll
            for (int first = 0; first < E; first += 4) {
                int32_t av[4], old[4], original[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t at = base + grp + G * (first + k);
                    av[k] = __ldcs(acc + at);
                    old[k] = d.n_mont ? __ldcs(output + at) : 0;
                    original[k] = store ? __ldcs(routed.first + y_offset + at) : 0;
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t at = base + grp + G * (first + k);
                    const int32_t value = gl_moddown_finish(av[k], cnorm(v[first + k], q), old[k],
                        d.m_mont, d.n_mont, q, q_inv);
                    if (store) gl_moddown_output<true>(routed, at, value, y_offset, original[k]);
                    else output[at] = value;
                }
            }
        } else if (acc == nullptr) {
            // A plain forward pair (the tail's shadows).
#pragma unroll
            for (int e = 0; e < E; ++e) output[base + grp + G * e] = cnorm(v[e], q);
        } else {
            // Loads before stores that may alias the next inputs.
            int32_t acc_value[E], out_value[E];
#pragma unroll
            for (int e = 0; e < E; ++e) {
                const size_t at = base + grp + G * e;
                acc_value[e] = __ldcs(acc + at);
                out_value[e] = ADD_OLD && d.n_mont ? __ldcs(output + at) : 0;
            }
#pragma unroll
            for (int e = 0; e < E; ++e)
                output[base + grp + G * e] = gl_moddown_finish(acc_value[e], cnorm(v[e], q),
                    out_value[e], d.m_mont, ADD_OLD ? d.n_mont : 0, q, q_inv);
        }
    }
}

}  // namespace

void gl_device_ntt_x_slice(const GLNTTLaunch& launch,
                           const GLNTTTables& tables,
                           size_t tile_extent) {
    if (launch.planes.empty()) return;
    gl_device_require(tile_extent != 0 && tile_extent <= tables.n(),
        "gl_device_ntt_x_slice: invalid tile extent");
    const bool inverse = launch.dir == GLNTTDirection::kInverse;

    const auto run = [&]<int N>() {
        const size_t lines = tables.phi() * tile_extent;
        gl_device_require(lines % kXLines<N> == 0, "gl_device_ntt_x_slice: phi y is not a whole number of blocks");
        gl_device_for_each_batch<GLPlaneRef, kMaxSlicePlanesPerLaunch>(launch.planes, [&](const auto& batch, int chunk) {
            const dim3 grid(static_cast<unsigned>(lines / kXLines<N>), static_cast<unsigned>(chunk));
            const auto kernel = inverse ? gl_ntt_x_kernel<N, true, 0> : gl_ntt_x_kernel<N, false, 0>;
            kernel<<<grid, kXLanes<N> * kXLines<N>, 0, launch.stream>>>(batch, tables.device_limb_tables());
            GL_CUDA_CHECK_LAST();
        });
    };
    if (tables.n() == 256) run.template operator()<256>();
    else run.template operator()<128>();
}

template <int N, int PAIRS>
void launch_x_pairs(const GLXPair* pairs, size_t count, size_t lines, bool finish,
                    const GLLimbTables* limbs, cudaStream_t stream) {
    constexpr int L = kXLines<N>, threads = 2 * kXLanes<N> * L;
    gl_device_require(lines % L == 0, "gl_device_ntt_x_pairs: phi y is not a whole number of blocks");
    gl_device_for_each_batch<GLXPair, PAIRS>({pairs, count},
        [&](const auto& batch, int take) {
        const dim3 grid(static_cast<unsigned>(lines / L), static_cast<unsigned>(take));
        const bool output_store = finish && std::any_of(batch.begin(), batch.begin() + take,
            [](const auto& p) { return p.output_u || p.output_v; });
        if (output_store)
            gl_ntt_x_kernel<N, false, 3, L, PAIRS>
                <<<grid, threads, 0, stream>>>(batch, limbs);
        else if (finish) {
            const bool add = std::any_of(batch.begin(), batch.begin() + take,
                [](const auto& p) { return p.n_mont != 0; });
            const auto kernel = add ? gl_ntt_x_kernel<N, false, 2, L, PAIRS>
                                    : gl_ntt_x_kernel<N, false, 2, L, PAIRS, false>;
            kernel<<<grid, threads, 0, stream>>>(batch, limbs);
        } else
            gl_ntt_x_kernel<N, false, 1, L, PAIRS>
                <<<grid, threads, 0, stream>>>(batch, limbs);
        GL_CUDA_CHECK_LAST();
    });
}

void gl_device_ntt_x_pairs(const GLXPair* pairs, size_t count, size_t lines, bool finish,
                           const GLLimbTables* limbs, cudaStream_t stream, size_t n) {
    const auto run = [&]<int N>() {
        if (count > kGlXPairMaxPairs)
            launch_x_pairs<N, kGlXPairWidePairs>(pairs, count, lines, finish, limbs, stream);
        else
            launch_x_pairs<N, kGlXPairMaxPairs>(pairs, count, lines, finish, limbs, stream);
    };
    if (n == 256) run.template operator()<256>();
    else run.template operator()<128>();
}

}
