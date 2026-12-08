#ifndef CUDA_GL_ELEMENTWISE_GL_ELEMENTWISE_KERNELS_CUH
#define CUDA_GL_ELEMENTWISE_GL_ELEMENTWISE_KERNELS_CUH

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <type_traits>

#include <cuda_runtime_api.h>
#include "runtime/gl_device_array.hpp"

#include "math/elementwise/gl_elementwise.hpp"
#include "math/modular/smod.cuh"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"

namespace cuda_gl {

template <bool Streaming, bool Centered = false>
__device__ int32_t affine_sum(const int32_t* const* src,
    const GLAffineCoefficients& c, size_t i, int32_t sum) {
    int32_t values[kMaxAffineTerms]{};
#pragma unroll
    for (size_t t = 0; t < kMaxAffineTerms; ++t)
        if (t < c.terms && src[t]) values[t] = Streaming ? __ldcs(src[t] + i) : src[t][i];
#pragma unroll
    for (size_t t = 0; t < kMaxAffineTerms; ++t) {
        if (t < c.terms && src[t] != nullptr) {
            const int32_t term = smul(values[t], c.scalar[t], c.q, c.q_inv);
            if constexpr (Centered) sum = cnorm(sum + term, c.q);
            else sum = sadd_mod(sum, term, c.q);
        }
    }
    return sum;
}

template <bool Affine, size_t Capacity>
static __global__ void degree2_product_kernel(
    __grid_constant__ const GLArray<
        std::conditional_t<Affine, GLTensorPlane, GLDegree2Plane>, Capacity> batch,
    size_t count, bool square = false) {
    GL_GRID_DEPENDENCY_WAIT();
    const auto p = batch[blockIdx.y];
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const int32_t l0 = p.d0[i], l1 = p.d1[i];
        const int32_t r0 = Affine ? __ldcs(p.r0 + i) : p.r0[i];
        const int32_t r1 = Affine ? __ldcs(p.r1 + i) : p.r1[i];
        const int32_t first = smul(l0, r1, p.q, p.q_inv);
        const int32_t cross = cnorm(!Affine && square ? first + first
            : first + smul(l1, r0, p.q, p.q_inv), p.q);
        int32_t d[3] = {smul(l0, r0, p.q, p.q_inv), cross, smul(l1, r1, p.q, p.q_inv)};
        if constexpr (Affine) {
#pragma unroll
            for (size_t comp = 0; comp < 3; ++comp) {
                if (p.scale_product) d[comp] = smul(d[comp], p.product, p.q, p.q_inv);
                d[comp] = affine_sum<true, true>(p.src[comp], p.coeff, i, d[comp]);
                if (comp == 0) d[comp] = cnorm(d[comp] + p.coeff.constant, p.q);
            }
        }
        // All sources are read before the writes: the affine caller reuses rhs[0] for d2.
        p.d0[i] = d[0]; p.d1[i] = d[1]; p.d2[i] = d[2];
    }
}

template <int Broadcast>
__device__ __forceinline__ size_t broadcast_index(size_t i, GLBroadcast b) {
    const uint32_t j = static_cast<uint32_t>(i);
    if constexpr (Broadcast == 1) return j >> b.n_shift;
    else if constexpr (Broadcast == 2) return (b.slice.div(j) << b.n_shift) | (j & ((1u << b.n_shift) - 1));
    else if constexpr (Broadcast == 3) return b.slice.mod(j);
    else return i;
}

template <int Broadcast>
static __global__ void pointwise_mul_kernel(
    __grid_constant__ const GLArray<GLPointwiseMulPlane, kMaxPointwiseMulPlanes> batch,
    size_t count, GLBroadcast b) {
    GL_GRID_DEPENDENCY_WAIT();
    const GLPointwiseMulPlane plane = batch[blockIdx.y];
    const GLSModConst c = plane.smod;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += stride) {
        const int32_t m = Broadcast ? plane.m[broadcast_index<Broadcast>(i, b)] : __ldcs(plane.m + i);
        const int32_t v0 = __ldcs(plane.c0 + i);
        const int32_t v1 = __ldcs(plane.c1 + i);
        plane.o0[i] = smul(v0, m, c.q, c.q_inv);
        plane.o1[i] = smul(v1, m, c.q, c.q_inv);
    }
}

}  // namespace cuda_gl

#endif
