#include "operations/arith/gl_device_weights_kernels.hpp"

#include "runtime/cuda_check.cuh"

#include <algorithm>

#include <cuda_fp16.h>

namespace cuda_gl {
namespace {

constexpr uint32_t kN = 128, kLogN = 7, kStrip = 16, kLogStrip = 4, kTile = 32, kThreads = 256;

// x 2^shift rounded to an integer from its FP32 bits (|x| 2^shift < 2^62; subnormals are zero).
__device__ __forceinline__ long long fixed(float x, int shift) {
    const uint32_t bits = __float_as_uint(x), e = (bits >> 23) & 0xff;
    if (!e) return 0;
    const long long m = (bits & 0x7fffff) | 0x800000;
    const int s = int(e) - 150 + shift;
    const long long v = s >= 0 ? m << s : s > -32 ? (m + (1ll << (-s - 1))) >> -s : 0;
    return bits >> 31 ? -v : v;
}

// Values in 64-bit fixed point below 2^50, so the 12 transform stages stay exact below 2^62.
template <bool Half>
__global__ void rotate_axis_kernel(const void* src, float* dst, uint32_t cols, bool along_rows, uint32_t seg,
                                   uint32_t width, const float* scale, const float* signs, float norm) {
    extern __shared__ long long v[];
    __shared__ uint32_t top;
    const uint32_t line = blockIdx.x, first = blockIdx.y * seg;
    const auto at = [&](uint32_t a) { return along_rows ? size_t(a) * cols + line : size_t(line) * cols + a; };
    if (threadIdx.x == 0) top = 0;
    __syncthreads();
    uint32_t local = 0;
#pragma unroll 8
    for (uint32_t j = threadIdx.x; j < seg; j += blockDim.x) {
        const uint32_t a = first + j;
        float x = Half ? __half2float(__ushort_as_half(static_cast<const uint16_t*>(src)[at(a)]))
                       : static_cast<const float*>(src)[at(a)];
        if (scale) x *= scale[a];
        if (signs) x *= signs[a & (width - 1)];
        local = max(local, (__float_as_uint(x) >> 23) & 0xff);
        v[j] = __float_as_uint(x);
    }
    atomicMax(&top, local);
    __syncthreads();
    const int shift = 176 - int(top);
    for (uint32_t j = threadIdx.x; j < seg; j += blockDim.x) v[j] = fixed(__uint_as_float(uint32_t(v[j])), shift);
    for (uint32_t h = 1; h < width; h <<= 1) {
        __syncthreads();
        for (uint32_t k = threadIdx.x; k < (seg >> 1); k += blockDim.x) {
            const uint32_t i = ((k & ~(h - 1)) << 1) | (k & (h - 1));
            const long long p = v[i], q = v[i + h];
            v[i] = p + q, v[i + h] = p - q;
        }
    }
    __syncthreads();
#pragma unroll 8
    for (uint32_t j = threadIdx.x; j < seg; j += blockDim.x)
        dst[at(first + j)] = scalbnf(__ll2float_rn(v[j]), -shift) * norm;
}

__device__ __forceinline__ float weight(const GLWeightView& w, uint32_t i, uint32_t o) {
    if (i >= w.in_count || o >= w.out_count) return 0.0f;
    const int32_t r = w.in[i], c = w.out[o];
    if (r < 0 || c < 0) return 0.0f;
    return w.m[w.transposed ? size_t(c) * w.stride + uint32_t(r) : size_t(r) * w.stride + uint32_t(c)];
}

// z' = P z + Q conj z from the 2 x 2 real map of the (re, im) features.
template <class T, class T2>
__device__ __forceinline__ void pair_map(const GLWeightView& w, uint32_t in_re, uint32_t out_re, bool real_inputs,
                                         T2& p, T2& q) {
    const T s = T(w.scale), h = T(0.5) * s;
    if (real_inputs) {
        p = {s * T(weight(w, in_re, out_re)), s * T(weight(w, in_re, out_re + kN))}, q = {};
        return;
    }
    const T a = weight(w, in_re, out_re), b = weight(w, in_re + kN, out_re);
    const T c = weight(w, in_re, out_re + kN), d = weight(w, in_re + kN, out_re + kN);
    p = {h * (a + d), h * (c - b)}, q = {h * (a - d), h * (c + b)};
}

__global__ void slice_columns_kernel(GLWeightView w, float2* u, uint32_t log_blocks, uint32_t log_babies,
                                     uint32_t in_slices, bool real_inputs) {
    __shared__ float2 tile[2][kStrip][kN + 1];
    const uint32_t blocks = 1u << log_blocks, babies = 1u << log_babies, parts = real_inputs ? 1 : 2;
    const uint32_t strip = blockIdx.x & (kN / kStrip - 1), bo = (blockIdx.x >> (kLogN - kLogStrip)) & (blocks - 1);
    const uint32_t c = blockIdx.x >> (kLogN - kLogStrip + log_blocks), i = blockIdx.y, o = blockIdx.z;
    const uint32_t x0 = strip * kStrip, out0 = (o * blocks + bo) * 2 * kN;
    const uint32_t in0 = real_inputs ? (i * blocks + c) * kN : (i * blocks + c) * 2 * kN;
    for (uint32_t t = threadIdx.x; t < kStrip * kN; t += blockDim.x) {
        const uint32_t xl = w.transposed ? t & (kStrip - 1) : t >> kLogN, xo = w.transposed ? t >> kLogStrip : t & (kN - 1);
        pair_map<float>(w, in0 + x0 + xl, out0 + xo, real_inputs, tile[0][xl][xo], tile[1][xl][xo]);
    }
    __syncthreads();
    const uint32_t giants = blocks << (kLogN - log_babies), db = (c - bo) & (blocks - 1);
    for (uint32_t t = threadIdx.x; t < parts * kN * kStrip; t += blockDim.x) {
        const uint32_t xl = t & (kStrip - 1), d = (t >> kLogStrip) & (kN - 1), part = t >> (kLogStrip + kLogN);
        const uint32_t xi = x0 + xl, bx = d & (babies - 1), g = (db << (kLogN - log_babies)) + (d >> log_babies);
        const size_t pt = ((size_t(o * giants + g) * in_slices + i) * parts + part) * babies + bx;
        u[(pt * blocks + c) * kN + ((xi - bx) & (kN - 1))] = tile[part][xl][(xi - d) & (kN - 1)];
    }
}

__device__ __forceinline__ double2 times(double2 z, const double* f, uint32_t i) {
    const double x = f[2 * i], y = f[2 * i + 1];
    return {z.x * x - z.y * y, z.x * y + z.y * x};
}

__global__ void blocked_operand_kernel(GLWeightView w, void* p, void* q, bool wide, uint32_t log_blocks,
                                       uint32_t babies, uint32_t k, uint32_t j, uint32_t g, uint32_t a,
                                       bool real_inputs, GLMonomial rows, GLMonomial cols) {
    __shared__ double2 tile[2][kTile][kTile + 1];
    const uint32_t blocks = 1u << log_blocks, m = blockIdx.x >> 4;
    const uint32_t r0 = ((blockIdx.x >> 2) & 3) * kTile, c0 = (blockIdx.x & 3) * kTile;
    const uint32_t in_block = blocks * j + ((m + a) & (blocks - 1));
    const uint32_t out_block = blocks * k + ((m + blocks - babies * g) & (blocks - 1));
    const uint32_t in0 = (real_inputs ? kN : 2 * kN) * in_block, out0 = 2 * kN * out_block;
    for (uint32_t t = threadIdx.x; t < kTile * kTile; t += blockDim.x) {
        const uint32_t rl = w.transposed ? t & (kTile - 1) : t >> 5, cl = w.transposed ? t >> 5 : t & (kTile - 1);
        const uint32_t r = r0 + rl, c = c0 + cl;
        double2 zp, zq;
        pair_map<double>(w, in0 + (rows.perm ? uint32_t(rows.perm[r]) : r),
                         out0 + (cols.perm ? uint32_t(cols.perm[c]) : c), real_inputs, zp, zq);
        if (rows.perm) zp = times(zp, rows.factor, r), zq = times(zq, rows.factor, r);
        if (cols.perm) zp = times(zp, cols.factor, c), zq = times(zq, cols.factor, c);
        tile[0][rl][cl] = zp, tile[1][rl][cl] = zq;
    }
    __syncthreads();
    for (uint32_t t = threadIdx.x; t < kTile * kTile; t += blockDim.x) {
        const uint32_t rl = t >> 5, cl = t & (kTile - 1);
        const size_t e = (size_t(m) * kN + r0 + rl) * kN + c0 + cl;
        for (uint32_t part = 0; part < (q ? 2u : 1u); ++part) {
            const double2 z = tile[part][rl][cl];
            void* out = part ? q : p;
            if (wide) static_cast<double2*>(out)[e] = z;
            else static_cast<float2*>(out)[e] = make_float2(float(z.x), float(z.y));
        }
    }
}

__global__ void complex_products_kernel(const double2* left, size_t left_stride, const double2* right,
                                        size_t right_stride, float2* out) {
    __shared__ double2 lt[kTile][kTile + 1], rt[kTile][kTile + 1];
    const uint32_t b = blockIdx.y, r0 = (blockIdx.x >> 2) * kTile, c0 = (blockIdx.x & 3) * kTile;
    const uint32_t tx = threadIdx.x & (kTile - 1), ty = threadIdx.x >> 5;
    const double2 *l = left + b * left_stride, *r = right + b * right_stride;
    double2 acc[4] = {};
    for (uint32_t k0 = 0; k0 < kN; k0 += kTile) {
        for (uint32_t t = threadIdx.x; t < kTile * kTile; t += blockDim.x) {
            lt[t >> 5][t & 31] = l[(r0 + (t >> 5)) * kN + k0 + (t & 31)];
            rt[t >> 5][t & 31] = r[(k0 + (t >> 5)) * kN + c0 + (t & 31)];
        }
        __syncthreads();
        for (uint32_t kk = 0; kk < kTile; ++kk) {
            const double2 y = rt[kk][tx];
            for (uint32_t s = 0; s < 4; ++s) {
                const double2 x = lt[ty + 8 * s][kk];
                acc[s].x = fma(x.x, y.x, fma(-x.y, y.y, acc[s].x));
                acc[s].y = fma(x.x, y.y, fma(x.y, y.x, acc[s].y));
            }
        }
        __syncthreads();
    }
    for (uint32_t s = 0; s < 4; ++s) {
        const size_t e = (size_t(b) * kN + r0 + ty + 8 * s) * kN + c0 + tx;
        out[e] = make_float2(float(acc[s].x), float(acc[s].y));
    }
}

uint32_t log2_exact(uint32_t v) {
    gl_device_check(v && !(v & (v - 1)), "a power of two");
    return uint32_t(__builtin_ctz(v));
}

}  // namespace

void launch_rotate_axis(const void* src, bool half, float* dst, uint32_t rows, uint32_t cols, bool along_rows,
                        uint32_t width, const float* scale, const float* signs, float norm) {
    const uint32_t axis = along_rows ? rows : cols, lines = along_rows ? cols : rows;
    const uint32_t seg = std::min<uint32_t>(axis & (0u - axis), 4096);
    log2_exact(width);
    gl_device_check(width <= seg && axis / seg <= 65535, "launch_rotate_axis: runs of a power of two dividing the axis");
    const dim3 grid(lines, axis / seg);
    const size_t smem = seg * sizeof(long long);
    constexpr uint32_t kRotateThreads = 512;
    if (half) rotate_axis_kernel<true><<<grid, kRotateThreads, smem>>>(src, dst, cols, along_rows, seg, width, scale, signs, norm);
    else rotate_axis_kernel<false><<<grid, kRotateThreads, smem>>>(src, dst, cols, along_rows, seg, width, scale, signs, norm);
    GL_CUDA_CHECK_LAST();
}

void launch_slice_columns(const GLWeightView& w, void* u, uint32_t blocks, uint32_t babies, uint32_t in_slices,
                          uint32_t out_slices, bool real_inputs) {
    const uint32_t log_blocks = log2_exact(blocks), log_babies = log2_exact(babies);
    gl_device_check(babies <= kN, "launch_slice_columns: babies divide n");
    const dim3 grid((kN / kStrip) * blocks * blocks, in_slices, out_slices);
    slice_columns_kernel<<<grid, kThreads>>>(w, static_cast<float2*>(u), log_blocks, log_babies, in_slices, real_inputs);
    GL_CUDA_CHECK_LAST();
}

void launch_blocked_operand(const GLWeightView& w, void* p, void* q, bool wide, uint32_t blocks, uint32_t babies,
                            uint32_t k, uint32_t j, uint32_t g, uint32_t a, bool real_inputs, GLMonomial rows,
                            GLMonomial cols) {
    const uint32_t log_blocks = log2_exact(blocks);
    blocked_operand_kernel<<<blocks * 16, kThreads>>>(w, p, q, wide, log_blocks, babies, k, j, g, a, real_inputs, rows,
                                                      cols);
    GL_CUDA_CHECK_LAST();
}

void launch_complex_products(const void* left, size_t left_stride, const void* right, size_t right_stride, void* out,
                             uint32_t count) {
    complex_products_kernel<<<dim3(16, count), kThreads>>>(static_cast<const double2*>(left), left_stride,
                                                           static_cast<const double2*>(right), right_stride,
                                                           static_cast<float2*>(out));
    GL_CUDA_CHECK_LAST();
}

}  // namespace cuda_gl
