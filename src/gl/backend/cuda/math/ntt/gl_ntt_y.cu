#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>
#include "runtime/gl_device_array.hpp"

#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_require.hpp"
#include "runtime/gl_device_batch.cuh"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "math/ntt/gl_ntt_y_tile.cuh"
#include "math/modular/smod.cuh"

namespace cuda_gl {
namespace {

constexpr int kWarpsPerBlock = kGlYWarpsPerBlock;
constexpr int kThreadsPerBlock = kGlYThreadsPerBlock;
constexpr int kColumns = 32;

constexpr int kMaxPlanesPerLaunch = 128;

// One block owns u(w) and v(w + phi/2), so the transpose and split-half exchange need no global staging.
template <int EvaluatedAxes, bool Normalize = true>
__global__ __launch_bounds__(1024) void gl_galois_transpose_kernel(
    __grid_constant__ const GLArray<GLPlaneRef, kMaxPlanesPerLaunch> batch,
    const GLLimbTables* __restrict__ limbs, int phi,
    const uint8_t* __restrict__ diagonals) {
    GL_GRID_DEPENDENCY_WAIT();
    constexpr int N = 128, STRIDE = N + 1, THREADS = 1024;
    extern __shared__ int32_t tile[];
    __shared__ int32_t twiddles[N];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int w = blockIdx.x, other_w = (w + phi / 2) % phi;
    const auto u = batch[2 * blockIdx.y], v = batch[2 * blockIdx.y + 1];
    const auto& lt = limbs[u.limb];
    const GLSModConst c = lt.smod;
    int32_t saved[N * N / THREADS];
#pragma unroll
    for (int i = 0; i < N * N / THREADS; ++i) {
        const int linear = tid + i * THREADS, y = linear / N, x = linear % N;
        saved[i] = __ldcs(v.ptr + (y * phi + other_w) * N + x);
        tile[y * STRIDE + x] = __ldcs(u.ptr + (y * phi + w) * N + x);
    }
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        const GLXTables xt = part ? lt.x_minus : lt.x_plus;
        if constexpr (EvaluatedAxes < 2) gl_y_stage_twiddles<N, false, THREADS>(twiddles, xt, tid);
        __syncthreads();
        // Y commutes with X: evaluated X skips X; evaluated XY skips both.
#pragma unroll
        for (int axis = 0; axis < 2 - EvaluatedAxes; ++axis) {
#pragma unroll
            for (int line = warp; line < N; line += THREADS / 32) {
                int32_t values[N / 32];
#pragma unroll
                for (int r = 0; r < N / 32; ++r) {
                    const int pos = lane + 32 * r;
                    values[r] = tile[axis ? line * STRIDE + pos : pos * STRIDE + line];
                }
                gl_y_butterfly<N, false>(values, twiddles, xt, c, lane);
#pragma unroll
                for (int r = 0; r < N / 32; ++r) {
                    const int pos = lane + 32 * r;
                    tile[axis ? line * STRIDE + pos : pos * STRIDE + line] = values[r];
                }
            }
            __syncthreads();
        }
        int32_t* const output = part ? u.ptr : v.ptr;
        const int out_w = part ? w : other_w;
        const uint8_t* const slots = diagonals + (1 - part) * N * N;
        for (int linear = tid; linear < N * N; linear += THREADS) {
            const int k = linear / N, x = linear % N;
            const int32_t value = tile[(N - 1 - x) * STRIDE + N - 1 - slots[linear]];
            output[(k * phi + out_w) * N + x] = Normalize ? smul(value, xt.n_inv, c.q, c.q_inv) : cnorm(value, c.q);
        }
        __syncthreads();
        if (part == 0) {
#pragma unroll
            for (int i = 0; i < N * N / THREADS; ++i) {
                const int linear = tid + i * THREADS;
                tile[(linear / N) * STRIDE + linear % N] = saved[i];
            }
        }
    }
}

template <int N, bool Normalize>
__global__ __launch_bounds__(256) void gl_galois_gather_kernel(
    __grid_constant__ const GLArray<GLPlaneRef, kMaxPlanesPerLaunch> batch,
    const GLLimbTables* __restrict__ limbs, int phi, const uint8_t* __restrict__ diagonals) {
    GL_GRID_DEPENDENCY_WAIT();
    const GLPlaneRef out = batch[blockIdx.z];
    const GLSModConst c = limbs[out.limb].smod;
    const unsigned linear = blockIdx.x * 256u + threadIdx.x, k = linear / N, x = linear % N;
    const unsigned w = blockIdx.y, w_src = w + phi / 2 < unsigned(phi) ? w + phi / 2 : w - phi / 2;
    const uint8_t* const slots = diagonals + (out.part ? N * N : 0);
    const int32_t value = out.input[((N - 1 - x) * unsigned(phi) + w_src) * N + N - 1 - slots[linear]];
    out.ptr[(k * unsigned(phi) + w) * N + x] = Normalize ? smul(value, limbs[out.limb].x_plus.n_inv, c.q,
                                                                      c.q_inv) : cnorm(value, c.q);
}

template <int N, bool INVERSE, int MODE>
__global__ __launch_bounds__(kThreadsPerBlock) void gl_ntt_y_kernel(
    __grid_constant__ const GLArray<GLPlaneRef, kMaxPlanesPerLaunch> batch,
    const GLLimbTables* __restrict__ limbs,
    int line_count, const uint8_t* __restrict__ diagonals) {
    GL_GRID_DEPENDENCY_WAIT();
    constexpr int C = kColumns;
    constexpr int TILE_WORDS = N * C;
    constexpr int STRIDE = C + 1;
    constexpr int COLUMN_PASSES = C / kWarpsPerBlock;
    static_assert(C % kWarpsPerBlock == 0);

    __shared__ int32_t s_data[N * STRIDE];
    __shared__ int32_t s_tab[INVERSE ? 2 * N : N];

    const auto& batch_ref = batch;
    const GLPlaneRef pr = batch_ref[blockIdx.y];
    const GLLimbTables* lt = limbs + pr.limb;
    GLXTables xt = (pr.part == 0) ? lt->x_plus : lt->x_minus;
    const GLSModConst c = lt->smod;
    if constexpr (MODE != 0 && INVERSE) {
        // Reconstruct with T, not n^-1 T: normalization applies to the public input before ModUp, never to the
        // keyswitch error.
        xt.inv_scaled = xt.inv;
        xt.n_inv = c.one_mont;
        xt.final_psi_n_inv = xt.final_psi;
    }
    const int tid = static_cast<int>(threadIdx.x % kThreadsPerBlock);
    const int column_begin = static_cast<int>(blockIdx.x) * C;
    const int32_t* const input = pr.input != nullptr ? pr.input : pr.ptr;
    const uint8_t* const slot = MODE == 0 ? nullptr : diagonals + pr.part * N * N;

    gl_y_stage_twiddles<N, INVERSE, kThreadsPerBlock>(s_tab, xt, tid);

    for (int linear = tid; linear < TILE_WORDS; linear += kThreadsPerBlock) {
        const int y = linear / C;
        const int column = linear - y * C;
        const int global_column = column_begin + column;
        int32_t value = 0;
        if (global_column < line_count) {
            value = __ldcs(input + static_cast<size_t>(y) * line_count + global_column);
        }
        s_data[(MODE == 1 && INVERSE ? slot[y * N + global_column % N] : y) * STRIDE + column] = value;
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int pass = 0; pass < COLUMN_PASSES; ++pass) {
        const int column = warp + pass * kWarpsPerBlock;
        int32_t v[N / 32];
#pragma unroll
        for (int r = 0; r < N / 32; ++r) {
            v[r] = s_data[(lane + 32 * r) * STRIDE + column];
        }
        gl_y_butterfly<N, INVERSE>(v, s_tab, xt, c, lane);
#pragma unroll
        for (int r = 0; r < N / 32; ++r) {
            s_data[(lane + 32 * r) * STRIDE + column] = v[r];
        }
    }
    __syncthreads();

    for (int linear = tid; linear < TILE_WORDS; linear += kThreadsPerBlock) {
        const int y = linear / C;
        const int column = linear - y * C;
        const int global_column = column_begin + column;
        if (global_column < line_count) {
            const int x = global_column % N;
            int32_t value = s_data[(MODE == 1 && !INVERSE ? slot[y * N + x] : y) * STRIDE + column];
            if constexpr (MODE != 0 && !INVERSE) value = smul(value, xt.n_inv, c.q, c.q_inv);
            pr.ptr[static_cast<size_t>(y) * line_count + global_column] = INVERSE || MODE != 0 ? value : cnorm(value, c.q);
        }
    }
}

}  // namespace

void gl_device_galois_transpose(const GLNTTLaunch& launch, const GLNTTTables& tables, int evaluated_axes, bool normalize,
                                std::span<int32_t> scratch) {
    if (launch.planes.empty()) return;
    if (!launch.diagonals || launch.planes.size() % 2 || evaluated_axes < 0 || evaluated_axes > 2 || (!normalize && evaluated_axes != 0))
        throw std::invalid_argument("Galois transpose requires paired planes, diagonal slots and 0/1/2 evaluated axes");
    if (tables.n() == 256) {
        constexpr int N = 256;
        const size_t elems = size_t(N) * N * tables.phi(), pairs = scratch.size() / (2 * elems);
        gl_device_require(pairs != 0 && elems < (size_t{1} << 32), "Galois transpose: scratch below two full planes");
        const auto gather = normalize ? gl_galois_gather_kernel<N, true> : gl_galois_gather_kernel<N, false>;
        for (size_t first = 0; first < launch.planes.size(); first += 2 * pairs) {
            const size_t count = std::min(2 * pairs, launch.planes.size() - first);
            GLNTTLaunch transform{.stream = launch.stream};
            std::vector<GLPlaneRef> outputs;
            for (size_t i = 0; i < count; ++i) {
                const GLPlaneRef& p = launch.planes[first + i];
                int32_t* const staged = scratch.data() + i * elems;
                transform.planes.push_back({staged, p.limb, p.part, p.ptr});
                outputs.push_back({p.ptr, p.limb, p.part, scratch.data() + (i ^ 1) * elems});
            }
            if (evaluated_axes == 2)
                for (const auto& p : transform.planes)
                    GL_CUDA_CHECK(cudaMemcpyAsync(p.ptr, p.input, elems * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                                                  launch.stream));
            if (evaluated_axes == 0) {
                gl_device_ntt(transform, tables, GLAxis::X, N);
                for (auto& p : transform.planes) p.input = nullptr;
            }
            if (evaluated_axes < 2) gl_device_ntt(transform, tables, GLAxis::Y, N);
            gl_device_for_each_batch<GLPlaneRef, kMaxPlanesPerLaunch>(outputs, [&](const auto& batch, int take) {
                gather<<<dim3(N * N / 256, unsigned(tables.phi()), unsigned(take)), 256, 0, launch.stream>>>(
                    batch, tables.device_limb_tables(), int(tables.phi()), launch.diagonals);
                GL_CUDA_CHECK_LAST();
            });
        }
        return;
    }
    gl_device_require(tables.n() == 128, "Galois transpose: n = 128 or 256 only");
    constexpr int shared_bytes = 128 * 129 * sizeof(int32_t);
    const auto kernel = !normalize ? gl_galois_transpose_kernel<0, false> : evaluated_axes == 2 ? gl_galois_transpose_kernel<2>
        : evaluated_axes == 1 ? gl_galois_transpose_kernel<1> : gl_galois_transpose_kernel<0>;
    gl_device_smem_optin(kernel, shared_bytes);
    gl_device_for_each_batch<GLPlaneRef, kMaxPlanesPerLaunch>(launch.planes,
        [&](const auto& batch, int count) {
            kernel<<<dim3(tables.phi(), count / 2), 1024, shared_bytes, launch.stream>>>(
                batch, tables.device_limb_tables(), tables.phi(), launch.diagonals);
            GL_CUDA_CHECK_LAST();
        });
}

void gl_device_ntt_y(const GLNTTLaunch& launch, const GLNTTTables& tables) {
    if (launch.planes.empty()) return;
    const auto* limbs = tables.device_limb_tables();
    const bool inverse = launch.dir == GLNTTDirection::kInverse;
    const int lines = static_cast<int>(tables.phi() * tables.n());
    const auto pick = [&]<int N>() {
        return inverse ? (launch.diagonals ? gl_ntt_y_kernel<N, true, 1> : gl_ntt_y_kernel<N, true, 0>)
                       : launch.diagonals ? gl_ntt_y_kernel<N, false, 1> : gl_ntt_y_kernel<N, false, 0>;
    };
    const auto kernel = tables.n() == 256 ? pick.template operator()<256>() : pick.template operator()<128>();
    gl_device_for_each_batch<GLPlaneRef, kMaxPlanesPerLaunch>(launch.planes,
        [&](const auto& batch, int count) {
            const dim3 grid((lines + kColumns - 1) / kColumns, count);
            kernel<<<grid, kThreadsPerBlock, 0, launch.stream>>>(batch, limbs, lines, launch.diagonals);
            GL_CUDA_CHECK_LAST();
        });
}

}  // namespace cuda_gl
