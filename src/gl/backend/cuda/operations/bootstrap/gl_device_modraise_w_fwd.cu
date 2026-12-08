#include "runtime/gl_device_require.hpp"
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>
#include "runtime/gl_device_array.hpp"

#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "operations/bootstrap/gl_modraise.cuh"
#include "math/ntt/gl_ntt_cmem.cuh"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {
namespace {
#include "math/ntt/gl_rader_w_common.cuh"

// With two primes below 2^31, every four-term sum fits int64 (4 half < 2^63).
template <int N, int PHI>
__global__ void modraise_f4_kernel(__grid_constant__ const GLModRaiseBase base, int64_t* lifted, int comp) {
    GL_GRID_DEPENDENCY_WAIT();
    constexpr size_t rows = size_t(N) * PHI, Q = N / 4;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= Q * rows) return;
    int64_t re[4], im[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) gl_mr_lift(base, comp, i + j * Q * rows, re[j], im[j]);
    if (i < rows) {
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            const int64_t r = re[j]; re[j] = -im[j]; im[j] = r;
        }
    }
    const int64_t er = re[0] + re[2], ei = im[0] + im[2];
    const int64_t dr = re[0] - re[2], di = im[0] - im[2];
    const int64_t or_ = re[1] + re[3], oi = im[1] + im[3];
    const int64_t tr = re[1] - re[3], ti = im[1] - im[3];
    const size_t out = (i / rows * 4) * rows + i % rows, imag = N * rows;
    lifted[out] = er + or_; lifted[imag + out] = ei + oi;
    lifted[out + rows] = dr - ti; lifted[imag + rows + out] = di + tr;
    lifted[out + 2 * rows] = er - or_; lifted[imag + 2 * rows + out] = ei - oi;
    lifted[out + 3 * rows] = dr + ti; lifted[imag + 3 * rows + out] = di - tr;
}

template <int N, int PHI>
__global__ __launch_bounds__(256) void ctsx_wide_kernel(const int64_t* __restrict__ input,
    const int64_t* __restrict__ weights, uint64_t divisor, int64_t* __restrict__ out) {
    GL_GRID_DEPENDENCY_WAIT();
    constexpr size_t rows = size_t(N) * PHI;
    constexpr int Q = N / 4;
    const size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    // Outputs grouped by input quarter, so the quarter in use stays in L2.
    const int g = blockIdx.y / Q, y = 4 * (blockIdx.y % Q) + g, t = (N - y) & 3;
    if (row >= rows) return;
    __int128 re = 0, im = 0;
    for (int k = 0; k < Q; ++k) {
        const size_t index = (k * 4 + t) * rows + row;
        const int64_t ar = input[index], ai = input[N * rows + index];
        const int64_t br = weights[k * N + y], bi = weights[Q * N + k * N + y];
        re += __int128(ar) * br - __int128(ai) * bi;
        im += __int128(ar) * bi + __int128(ai) * br;
    }
    const auto divide = [&](const __int128 x) {
        const unsigned __int128 mag = x < 0 ? -x : x;
        const int64_t q = static_cast<int64_t>((mag + divisor / 2) / divisor);
        return x < 0 ? -q : q;
    };
    out[y * rows + row] = divide(re);
    out[(N + y) * rows + row] = divide(im);
}

struct WCtsExpandLoadOp {
    const int64_t* quotient;
    const GLCtSFinishTarget* target;
    size_t plane_off;
    __device__ __forceinline__ int32_t operator()(const int32_t*, size_t offset, const GLSModConst& c) const {
        constexpr size_t count = 128 * 128 * 256;
        const size_t i = plane_off + offset;
        return gl_mr_reduce_split(quotient[i], quotient[count + i], c.q, c.q_inv,
            target->r2, target->r3, target->i_root);
    }
};

__global__ __launch_bounds__(kThreads, 2) void ctsx_expand_w_kernel(const int64_t* quotient,
    __grid_constant__ const GLArray<GLCtSFinishTarget, kGlCtsFinishMaxPlanes> batch,
    const GLLimbTables* limbs) {
    GL_GRID_DEPENDENCY_WAIT();
    __shared__ int32_t S[kPhi][kLanes];
    const auto tg = batch[blockIdx.x];
    const auto& lt = limbs[tg.limb];
    const int j = threadIdx.x & 31, g = threadIdx.x >> 5;
    const size_t off = static_cast<size_t>(blockIdx.y) * kPhi * 128 + blockIdx.z * kLanes + j;
    const WCtsExpandLoadOp load{quotient, &batch[blockIdx.x], off};
    const GLWPlaneStoreOp store{tg.out + off, size_t(128), true};
    rader256_forward_apply<kLanes, false>(tg.out + off, 128, &S[0][0], lt.rader, j, g, lt.smod, load, store);
}

} // namespace

void launch_ctsx_wide(const GLModRaiseBase& base, int comp, int64_t* lifted,
    const int64_t* weights, uint64_t divisor, int64_t* quotient, size_t n, size_t phi) {
    const auto run = [&]<int N, int PHI>() {
        constexpr size_t rows = size_t(N) * PHI;
        modraise_f4_kernel<N, PHI><<<(N / 4 * rows + 255) / 256, 256>>>(base, lifted, comp);
        GL_CUDA_CHECK_LAST();
        ctsx_wide_kernel<N, PHI><<<dim3((rows + 255) / 256, N), 256>>>(lifted, weights, divisor, quotient);
        GL_CUDA_CHECK_LAST();
    };
    if (n == 256 && phi == 126) return run.template operator()<256, 126>();
    gl_device_check(n == 128 && phi == 256, "CtS-X: no kernel for this ring");
    run.template operator()<128, 256>();
}

void launch_ctsx_expand(const int64_t* quotient, const std::vector<GLCtSFinishTarget>& targets,
                        const GLNTTTables& tables) {
    if (tables.p() == 127) return gl_device_ntt_w127_expand(targets, quotient, tables);
    gl_device_check(tables.n() == 128 && tables.phi() == 256, "CtS-X expand: no kernel for this ring");
    gl_device_for_each_batch<GLCtSFinishTarget, kGlCtsFinishMaxPlanes>(targets, [&](const auto& batch, int take) {
        ctsx_expand_w_kernel<<<dim3(take, 128, 128 / kLanes), kThreads>>>(quotient, batch, tables.device_limb_tables());
        GL_CUDA_CHECK_LAST();
    });
}

}  // namespace cuda_gl
