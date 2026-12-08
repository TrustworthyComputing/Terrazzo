#include "operations/bootstrap/gl_slice_x_kernels.hpp"
#include "gl/context/gl_key_seed.hpp"
#include "math/ntt/gl_ntt_x_slice.cuh"
#include "runtime/gl_device_batch.cuh"
#include "runtime/cuda_check.cuh"

namespace cuda_gl {
namespace {
// 5^e modulo 4N, the Galois exponent of diagonal power e.
__host__ __device__ constexpr int gl_slice_x_power(int e, int N) {
    int power = 1;
    for (int i = 0; i < e; ++i) power = power * 5 & (4 * N - 1);
    return power;
}
template <int N>
constexpr int kGlSliceXRows = N == 256 ? 7 : 16;
template <int N>
constexpr int kGlSliceXGroups = N / 64;

template <int N, int PHI>
__global__ __launch_bounds__(kGlSliceXGroups<N> * kGlSliceXRows<N> * N / 16, N == 128 ? 2 : 1) void slice_x_kernel(
    __grid_constant__ const GLArray<GLSliceXTarget, 128> batch,
    __grid_constant__ const GLKeySeedArgs seed, const GLLimbTables* limbs) {
    GL_GRID_DEPENDENCY_WAIT();
    constexpr int ROWS = kGlSliceXRows<N>, L = ROWS * N / 16, GROUPS = kGlSliceXGroups<N>, D = N / GROUPS,
                  PLANE = N * PHI;
    static_assert(PHI % ROWS == 0 && PHI / 2 % ROWS == 0);
    const auto t = batch[blockIdx.y];
    const auto c = limbs[t.limb].smod;
    const uint32_t mu = static_cast<uint32_t>(c.mu >> 32);
    const int group = static_cast<int>(threadIdx.x / L), local = static_cast<int>(threadIdx.x % L);
    const int first = 16 * (blockIdx.x * L + local);
    const int x = first & (N - 1), row = static_cast<int>(static_cast<unsigned>(local) / (N / 16)) * N + N - 1;
    __shared__ int4 rows[2][ROWS * N / 4];
    const size_t source = (ROWS * blockIdx.x + PHI / 2) % PHI * N / 4;
    for (int i = threadIdx.x; i < ROWS * N / 4; i += GROUPS * L) {
        rows[0][i] = reinterpret_cast<const int4*>(t.a)[source + i];
        rows[1][i] = reinterpret_cast<const int4*>(t.b)[source + i];
    }
    __syncthreads();
    const auto* a_rows = reinterpret_cast<const int32_t*>(rows[0]);
    const auto* b_rows = reinterpret_cast<const int32_t*>(rows[1]);
    int32_t b[16]{}, a[16]{};
    const auto add_a = [&](int e, int32_t product, uint32_t word) {
        a[e] = cnorm(a[e] + smul(product, gl_key_seed_center(word, c.q), c.q, c.q_inv), c.q);
    };
    const auto tile = [&](int k) { return k * (PLANE / 16) + first / 16; };
    int start = 1;
    for (int g = 0; g < group; ++g) start = start * gl_slice_x_power(D, N) & (4 * N - 1);
    uint16_t rejected[D];
#pragma unroll 1
    for (int i = 0, power = start; i < D; ++i, power = (power * 5) & (4 * N - 1)) {
        const int j = D * group + i, k = (power - 1) / 4;
        uint32_t words[16];
        const uint32_t miss = gl_key_seed_round(seed.seed, kGlKeySeedFamilyGaloisDiagonal, t.seed_elem, tile(k),
            0u, c.q, mu, 0xFFFFu, [&](int e, uint32_t word) { words[e] = word; });
        rejected[i] = static_cast<uint16_t>(miss);
        const uint4 map = *reinterpret_cast<const uint4*>(t.maps + k * N + x);
#pragma unroll
        for (int e4 = 0; e4 < 16; e4 += 4) {
            const int4 weight4 = *reinterpret_cast<const int4*>(t.weights + j * N + x + e4);
            const int4 key4 = __ldcs(reinterpret_cast<const int4*>(t.key + k * PLANE + first + e4));
            const int32_t weights[4] = {weight4.x, weight4.y, weight4.z, weight4.w};
            const int32_t keys[4] = {key4.x, key4.y, key4.z, key4.w};
            const uint32_t maps = (&map.x)[e4 / 4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int e = e4 + l, src = row - static_cast<int>((maps >> (8 * l)) & 255u);
                const int32_t product = smul(a_rows[src], weights[l], c.q, c.q_inv);
                if (((miss >> e) & 1u) == 0u) add_a(e, product, words[e]);
                // Two centered products fit int64 and share one Montgomery reduction.
                const int64_t sum = mul_wide_s32(b_rows[src], weights[l]) + mul_wide_s32(product, keys[l]);
                b[e] = cnorm(b[e] + cnorm(smred(sum, c.q, c.q_inv), c.q), c.q);
            }
        }
    }
    uint32_t need = rejected[0], round = 1u;
#pragma unroll 1
    for (int i = 0, power = start;;) {
        while (need == 0u && ++i < D) need = rejected[i], round = 1u, power = (power * 5) & (4 * N - 1);
        if (i == D) break;
        const int j = D * group + i, k = (power - 1) / 4;
        need = gl_key_seed_round(seed.seed, kGlKeySeedFamilyGaloisDiagonal, t.seed_elem, tile(k), round++,
            c.q, mu, need, [&](int e, uint32_t word) {
                add_a(e, smul(a_rows[row - t.maps[k * N + x + e]], t.weights[j * N + x + e], c.q, c.q_inv), word);
            });
    }
    auto& partial = reinterpret_cast<int32_t (&)[2][16][L]>(rows);
#pragma unroll 1
    for (int g = GROUPS - 1; g > 0; --g) {
        __syncthreads();
        if (group == g) {
#pragma unroll
            for (int e = 0; e < 16; ++e) partial[0][e][local] = a[e], partial[1][e][local] = b[e];
        }
        __syncthreads();
        if (group == 0) {
#pragma unroll
            for (int e = 0; e < 16; ++e) a[e] = cnorm(a[e] + partial[0][e][local], c.q), b[e] = cnorm(b[e] + partial[1][e][local], c.q);
        }
    }
    if (group) return;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        t.out_a[first + e] = a[e];
        t.out_b[first + e] = b[e];
    }
}
__global__ void slice_lift_kernel(__grid_constant__ const GLModRaiseBase base, int comp,
    __grid_constant__ const GLArray<GLCtSFinishTarget, 128> batch, const GLLimbTables* limbs) {
    GL_GRID_DEPENDENCY_WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto t = batch[blockIdx.y];
    const auto c = limbs[t.limb].smod;
    int64_t re, im;
    gl_mr_lift(base, comp, i, re, im);
    t.out[i] = gl_mr_reduce_split(re, im, c.q, c.q_inv, t.r2, t.r3, t.i_root);
}
}  // namespace
void launch_slice_x(const GLSliceXTarget* targets, size_t count, const GLKeySeedArgs& seed,
                    const GLLimbTables* limbs, size_t n, size_t phi) {
    const auto run = [&]<int N, int PHI>() {
        constexpr int threads = kGlSliceXGroups<N> * kGlSliceXRows<N> * N / 16;
        gl_device_for_each_batch<GLSliceXTarget, 128>({targets, count}, [&](const auto& b, int take) {
            slice_x_kernel<N, PHI><<<dim3(PHI / kGlSliceXRows<N>, take), threads>>>(b, seed, limbs);
            GL_CUDA_CHECK_LAST();
        });
    };
    if (n == 256 && phi == 126) return run.template operator()<256, 126>();
    gl_device_check(n == 128 && phi == 256, "slice X: no kernel for this ring");
    run.template operator()<128, 256>();
}
void launch_slice_lift(const GLModRaiseBase& base, int comp, const GLCtSFinishTarget* targets,
                       size_t count, const GLLimbTables* limbs, size_t plane) {
    gl_device_for_each_batch<GLCtSFinishTarget, 128>({targets, count}, [&](const auto& b, int take) {
        slice_lift_kernel<<<dim3(unsigned(plane / 256), take), 256>>>(base, comp, b, limbs);
        GL_CUDA_CHECK_LAST();
    });
}
}  // namespace cuda_gl
