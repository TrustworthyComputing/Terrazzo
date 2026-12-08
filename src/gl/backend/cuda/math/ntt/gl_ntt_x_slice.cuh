#ifndef CUDA_GL_NTT_X_SLICE_CUH
#define CUDA_GL_NTT_X_SLICE_CUH

#include <cstdint>

#include "math/ntt/gl_ntt_x_tile.cuh"

namespace cuda_gl {

// Conflict-free in both the strided (x = grp + G e) and consecutive (x = E grp + e) layouts.
template <int E>
__device__ __forceinline__ int gl_x_smem_col(int row) {
    return row ^ (row >> __builtin_ctz(E));
}

template <int N, int G>
__device__ __forceinline__ void gl_x_fwd_line(
    int32_t* __restrict__ line,
    int grp,
    const int32_t* __restrict__ tw,
    int32_t q,
    uint32_t q_inv,
    int32_t (&v)[N / G]) {
    constexpr int E = N / G;
    gl_x_fwd_stages_high<N, G, E>(v, tw, q, q_inv);
#pragma unroll
    for (int e = 0; e < E; ++e) {
        line[gl_x_smem_col<E>(grp + G * e)] = v[e];
    }
    __syncwarp();
#pragma unroll
    for (int e = 0; e < E; ++e) {
        v[e] = line[gl_x_smem_col<E>(E * grp + e)];
    }
    gl_x_fwd_stages_low<N, G, E>(
        v, tw, grp, q, q_inv);

    __syncwarp();
#pragma unroll
    for (int e = 0; e < E; ++e) {
        line[gl_x_smem_col<E>(E * grp + e)] = v[e];
    }
    __syncwarp();
#pragma unroll
    for (int e = 0; e < E; ++e) {
        v[e] = line[gl_x_smem_col<E>(grp + G * e)];
    }
}

template <int N, int G>
__device__ __forceinline__ void gl_x_inv_line(
    int32_t* __restrict__ tile, int grp, const GLXTables& xt,
    int32_t q, uint32_t q_inv, int32_t (&v)[N / G]) {
    constexpr int E = N / G;
#pragma unroll
    for (int t = 0; t < E; ++t) {
        tile[gl_x_smem_col<E>(grp + G * t)] = v[t];
    }
    __syncwarp();
#pragma unroll
    for (int e = 0; e < E; ++e) {
        v[e] = tile[gl_x_smem_col<E>(E * grp + e)];
    }
    gl_x_inv_stages_low<N, G, E>(
        v, xt.inv, xt.inv_scaled, grp, q, q_inv);
    __syncwarp();
#pragma unroll
    for (int e = 0; e < E; ++e) {
        tile[gl_x_smem_col<E>(E * grp + e)] = v[e];
    }
    __syncwarp();
#pragma unroll
    for (int t = 0; t < E; ++t) {
        v[t] = tile[gl_x_smem_col<E>(grp + G * t)];
    }
    gl_x_inv_stages_high<N, G, E>(
        v, xt, grp, q, q_inv);
}

}  // namespace cuda_gl

#endif  // CUDA_GL_NTT_X_SLICE_CUH
