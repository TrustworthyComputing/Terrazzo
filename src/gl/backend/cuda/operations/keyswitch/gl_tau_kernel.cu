#include <cstddef>
#include <cstdint>

#include "math/modular/smod.cuh"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"

namespace cuda_gl {
namespace {

template <int N, int PHI>
__global__ __launch_bounds__(kTauTile* kTauRows) void gl_tau_kernel(
    __grid_constant__ const GLArray<GLTauArgs, kTauBatch> batch,
    const uint32_t* w_src) {
    GL_GRID_DEPENDENCY_WAIT();
    const GLTauArgs& args = batch[blockIdx.z];
    __shared__ int32_t su[kTauTile][kTauTile + 1];
    __shared__ int32_t sv[kTauTile][kTauTile + 1];

    constexpr int n = N, kTiles = N / kTauTile;
    constexpr size_t phi = PHI;
    const auto tau_physical_index = [&](uint32_t w, int x, int y) {
        return (static_cast<size_t>(y) * phi + w) * n + x;
    };
    const int xo = static_cast<int>(blockIdx.x % kTiles) * kTauTile;
    const int yo = static_cast<int>(blockIdx.x / kTiles) * kTauTile;
    const uint32_t w_out = blockIdx.y;
    const uint32_t w_in = w_src[w_out];

    const int xs = n - yo - (kTauTile - 1);
    const int ys = n - xo - (kTauTile - 1);

    for (int r = static_cast<int>(threadIdx.y); r < kTauTile; r += kTauRows) {
        const int x = xs + static_cast<int>(threadIdx.x);
        const int y = ys + r;
        if (x < n && y < n) {  // x == n / y == n are the x' == 0 / y' == 0 cells
            const size_t idx = tau_physical_index(w_in, x, y);
            su[r][threadIdx.x] = args.in_u[idx];
            sv[r][threadIdx.x] = args.in_v[idx];
        }
    }
    __syncthreads();

    for (int r = static_cast<int>(threadIdx.y); r < kTauTile; r += kTauRows) {
        const int xp = xo + static_cast<int>(threadIdx.x);
        const int yp = yo + r;
        const int x = (yp != 0) ? (n - yp) : 0;
        const int y = (xp != 0) ? (n - xp) : 0;
        int32_t u;
        int32_t v;
        if (xp != 0 && yp != 0) {
            u = su[y - ys][x - xs];
            v = sv[y - ys][x - xs];
        } else {
            const size_t idx = tau_physical_index(w_in, x, y);
            u = args.in_u[idx];
            v = args.in_v[idx];
        }
        int32_t ou;
        int32_t ov;
        if (x != 0 && y != 0) {
            ou = -v;
            ov = -u;
        } else if (x == 0 && y == 0) {
            ou = v;
            ov = u;
        } else {
            ou = smul(v, args.neg_i_root, args.q, args.q_inv);
            ov = smul(u, args.i_root, args.q, args.q_inv);
        }
        const size_t odx = tau_physical_index(w_out, xp, yp);
        args.out_u[odx] = ou;
        args.out_v[odx] = ov;
    }
}

}  // namespace

void launch_tau(const GLTauArgs* planes, size_t count, const uint32_t* w_src, size_t n, size_t phi) {
    gl_device_check((n == 128 && phi == 256) || (n == 256 && phi == 126), "tau: no kernel for this ring");
    const auto kernel = n == 128 ? gl_tau_kernel<128, 256> : gl_tau_kernel<256, 126>;
    gl_device_for_each_batch<GLTauArgs, kTauBatch>({planes, count}, [&](const auto& batch, int take) {
        const dim3 grid(static_cast<unsigned>(n / kTauTile * (n / kTauTile)), static_cast<unsigned>(phi),
                        static_cast<unsigned>(take));
        kernel<<<grid, dim3(kTauTile, kTauRows)>>>(batch, w_src);
        GL_CUDA_CHECK_LAST();
    });
}

}  // namespace cuda_gl
