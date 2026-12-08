#include "operations/arith/gl_device_matmul_kernels.hpp"
#include "operations/arith/gl_device_product.hpp"

#include "math/modular/smod.cuh"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "math/ntt/gl_moddown_output.cuh"
#include "math/ntt/gl_ntt_cmem.cuh"
#include "math/ntt/gl_ntt_x_slice.cuh"
#include "math/ntt/ntt_tables.hpp"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"
#include "runtime/gl_device_require.hpp"


namespace cuda_gl {
namespace {

__device__ __forceinline__ int64_t packed_center_pow2(int64_t value, uint32_t bits) {
    const uint64_t mask = (uint64_t{1} << bits) - 1;
    const uint64_t low = static_cast<uint64_t>(value) & mask;
    return static_cast<int64_t>(low) -
        static_cast<int64_t>((low & (uint64_t{1} << (bits - 1))) ? mask + 1 : 0);
}

__device__ __forceinline__ int32_t packed_reduce_centered(int64_t value, const GLSModConst& c) {
    const uint64_t raw = static_cast<uint64_t>(value);
    uint64_t reduced = value < 0 ? uint64_t{0} - raw : raw;
    const uint64_t q = static_cast<uint32_t>(c.q);
    if (reduced >= q) {
        reduced -= __umul64hi(reduced, c.mu) * q;
        if (reduced >= q) reduced -= q;
    }
    if (value < 0 && reduced != 0) reduced = q - reduced;
    return static_cast<int32_t>(reduced > (q >> 1) ? reduced - q : reduced);
}

__device__ __forceinline__ int32_t packed_encode_split(
    int64_t real, int64_t imag, uint32_t fold_bits, uint32_t part,
    int32_t i_root_r2, const GLSModConst& c) {
    if (fold_bits) {
        real = packed_center_pow2(real, fold_bits);
        imag = packed_center_pow2(imag, fold_bits);
    }
    const int32_t r = smul(packed_reduce_centered(real, c), c.r2, c);
    const int32_t i = smul(packed_reduce_centered(imag, c), i_root_r2, c);
    return cnorm(part == 0 ? r + i : r - i, c.q);
}

// Exact INT8 tensor-core residue GEMM: bytes a_l of a against byte j of B 2^(8l) mod q, one Montgomery reduction.
template <int N, int BM, int BN, int KS>
struct TcShape {
    static constexpr int kTiles = (BM / 16) * (BN / 8), kThreads = 32 * kTiles * KS;
    static constexpr int kEntries = N * BN / kThreads;
    static constexpr size_t kShared = (size_t(N) * BM + 4 * size_t(BN) * N) * sizeof(uint32_t);
    static_assert(BM % 32 == 0 && BN % 8 == 0 && N % (8 * KS) == 0 && kEntries % 4 == 0 && kThreads <= 1024);
    static_assert(size_t(BN) * (BM + 4) * 4 + size_t(KS - 1) * kTiles * 4 * 32 * 8 <= 16 * size_t(BN) * N);
};

__device__ __forceinline__ uint32_t balanced_bytes(int32_t v) { return (uint32_t(v) + 0x80808080u) ^ 0x80808080u; }

template <int N, int BM, int BN, int KS, bool VIEW>
__global__ __launch_bounds__(TcShape<N, BM, BN, KS>::kThreads) void gl_matmul_tc_kernel(
    __grid_constant__ const GLArray<GLMatmulPlane, kMaxMatmulPlanes> batch, const GLLimbTables* __restrict__ limbs,
    int row_count, const uint32_t* __restrict__ w_src) {
    using S = TcShape<N, BM, BN, KS>;
    constexpr int T = S::kThreads, WR = BM / 16, E = S::kEntries, SO = BM + 4;
    GL_GRID_DEPENDENCY_WAIT();
    extern __shared__ __align__(16) uint32_t gl_matmul_tc_smem[];
    int32_t* const as = reinterpret_cast<int32_t*>(gl_matmul_tc_smem);  // [k][x]: the input, swizzled
    uint4* const bq = reinterpret_cast<uint4*>(gl_matmul_tc_smem + N * BM);  // [column][k][j]: byte j of B 2^(8l)
    const auto a_at = [](int k, int x) { return k * BM + (x ^ ((k & 3) << 3)); };
    const auto b_at = [](int col, int k) { return col * N + (k ^ ((col & 7) << 2)); };
    const GLMatmulPlane pl = batch[blockIdx.y];
    const GLSModConst c = limbs[pl.limb].smod;
    const int32_t q = c.q;
    const uint32_t q_inv = c.q_inv;
    const int row0 = static_cast<int>(blockIdx.x) * BM, t = static_cast<int>(threadIdx.x);
    for (int base = 0; base < N * BM / 4; base += 8 * T) {
        int4 v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = base + t + u * T, k = i / (BM / 4), x = i % (BM / 4) * 4;
            if (i < N * BM / 4) v[u] = *reinterpret_cast<const int4*>(pl.in + size_t(k) * row_count + row0 + x);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = base + t + u * T, k = i / (BM / 4), x = i % (BM / 4) * 4;
            if (i < N * BM / 4) *reinterpret_cast<int4*>(as + a_at(k, x)) = v[u];
        }
    }
    const int32_t w1 = smul(256, c.r2, q, q_inv), w2 = smul(w1, w1, q, q_inv), w3 = smul(w2, w1, q, q_inv);
    const int bk = t / (BN / E), bc = t % (BN / E) * E;
    const int32_t* const brow = pl.b + (pl.per_w ? (size_t(bk) * (row_count / N) +
        (VIEW ? int(w_src[row0 / N]) : row0 / N)) * N : size_t(bk) * N) + (VIEW ? 0 : bc);
    // A CCMM view reads B_w(k, col) = twist b(k, w_src(w), -col), twist = -i (part 0) or i, none at col = 0.
    const int32_t twist = VIEW ? (pl.part ? limbs[pl.limb].i_root : -limbs[pl.limb].i_root) : 0;
    const auto load_b = [&](const int32_t* at, int col) {
        if constexpr (!VIEW) {
            return *reinterpret_cast<const int4*>(at);
        } else {
            int32_t v[4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
                v[e] = bc + col + e ? smul(brow[N - bc - col - e], twist, q, q_inv) : brow[0];
            return make_int4(v[0], v[1], v[2], v[3]);
        }
    };
    int4 next[E / 4];
#pragma unroll
    for (int u = 0; u < E / 4; ++u) next[u] = load_b(brow + 4 * u, 4 * u);
    const int warp = t / 32, lane = t % 32, g = lane / 4, t4 = lane % 4;
    const int group = warp / S::kTiles, tile = warp % S::kTiles, r = 16 * (tile % WR), nc = 8 * (tile / WR);
    for (int c0 = 0; c0 < N; c0 += BN) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < E / 4; ++u) {
            const int32_t vals[4] = {next[u].x, next[u].y, next[u].z, next[u].w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int32_t v = vals[e];
                const uint32_t p0 = balanced_bytes(v), p1 = balanced_bytes(smul(v, w1, q, q_inv)),
                               p2 = balanced_bytes(smul(v, w2, q, q_inv)), p3 = balanced_bytes(smul(v, w3, q, q_inv));
                const uint32_t t0 = __byte_perm(p0, p1, 0x5140), t1 = __byte_perm(p2, p3, 0x5140);
                const uint32_t t2 = __byte_perm(p0, p1, 0x7362), t3 = __byte_perm(p2, p3, 0x7362);
                bq[b_at(bc + 4 * u + e, bk)] = make_uint4(__byte_perm(t0, t1, 0x5410), __byte_perm(t0, t1, 0x7632),
                                                           __byte_perm(t2, t3, 0x5410), __byte_perm(t2, t3, 0x7632));
            }
        }
        __syncthreads();
        if (c0 + BN < N)
#pragma unroll
            for (int u = 0; u < E / 4; ++u) next[u] = load_b(brow + c0 + BN + 4 * u, c0 + BN + 4 * u);
        int acc[4][4] = {};
#pragma unroll 4
        for (int kt = group * (N / KS / 8); kt < (group + 1) * (N / KS / 8); ++kt) {
            const int k = 8 * kt + t4;
            const uint32_t a0 = balanced_bytes(as[a_at(k, r + g)]), a1 = balanced_bytes(as[a_at(k, r + g + 8)]);
            const uint32_t a2 = balanced_bytes(as[a_at(k + 4, r + g)]), a3 = balanced_bytes(as[a_at(k + 4, r + g + 8)]);
            const uint4 lo = bq[b_at(nc + g, k)], hi = bq[b_at(nc + g, k + 4)];
            const uint32_t blo[4] = {lo.x, lo.y, lo.z, lo.w}, bhi[4] = {hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                    "{%0,%1,%2,%3};"
                    : "+r"(acc[j][0]), "+r"(acc[j][1]), "+r"(acc[j][2]), "+r"(acc[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(blo[j]), "r"(bhi[j]));
        }
        int64_t sum[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
            sum[e] = (int64_t(acc[0][e]) + 256 * int64_t(acc[1][e])) + 65536 * (int64_t(acc[2][e]) + 256 * int64_t(acc[3][e]));
        __syncthreads();
        int32_t* const os = reinterpret_cast<int32_t*>(bq);
        int64_t* const partial = reinterpret_cast<int64_t*>(os + BN * SO + (BN * SO) % 2);  // [group - 1][tile][e][lane]
        if constexpr (KS > 1) {
            if (group)
#pragma unroll
                for (int e = 0; e < 4; ++e) partial[(((group - 1) * S::kTiles + tile) * 4 + e) * 32 + lane] = sum[e];
            __syncthreads();
        }
        if (group == 0)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                int64_t total = sum[e];
                for (int h = 1; h < KS; ++h) total += partial[(((h - 1) * S::kTiles + tile) * 4 + e) * 32 + lane];
                // Fragment e: row r + g (+ 8 for e >= 2), column nc + 2 t4 + (e & 1).
                os[(nc + 2 * t4 + (e & 1)) * SO + r + g + 8 * (e >> 1)] = cnorm(smred(total, q, q_inv), q);
            }
        __syncthreads();
        for (int i = t; i < BN * BM / 4; i += T) {
            const int col = i / (BM / 4), x = i % (BM / 4) * 4;
            int4 v = *reinterpret_cast<const int4*>(os + col * SO + x);
            int4* const o = reinterpret_cast<int4*>(pl.out + size_t(c0 + col) * row_count + row0 + x);
            if (pl.accumulate) {
                const int4 old = *o;
                v.x = cnorm(cnorm(old.x, q) + pl.accumulate * v.x, q);
                v.y = cnorm(cnorm(old.y, q) + pl.accumulate * v.y, q);
                v.z = cnorm(cnorm(old.z, q) + pl.accumulate * v.z, q);
                v.w = cnorm(cnorm(old.w, q) + pl.accumulate * v.w, q);
            }
            *o = v;
        }
    }
}

template <int N, int BM, int BN, int KS>
void launch_tc_shape(const GLArray<GLMatmulPlane, kMaxMatmulPlanes>& batch, int planes_in_launch,
                     const GLLimbTables* d_limbs, int row_count, const uint32_t* w_src) {
    using S = TcShape<N, BM, BN, KS>;
    const auto kernel = w_src ? gl_matmul_tc_kernel<N, BM, BN, KS, true> : gl_matmul_tc_kernel<N, BM, BN, KS, false>;
    gl_device_smem_optin(kernel, S::kShared);
    kernel<<<dim3(static_cast<unsigned>(row_count / BM), static_cast<unsigned>(planes_in_launch)), S::kThreads,
           S::kShared>>>(batch, d_limbs, row_count, w_src);
    GL_CUDA_CHECK_LAST();
}

__device__ __forceinline__ float load(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ double load(const double* p, size_t i) { return p[i]; }

// Slot blockIdx.y rounds payload entry i; with log_n, entry (k, y) of a shared operand stored X-evaluated.
template <class T>
__global__ void gl_operand_kernel(const T* __restrict__ payload,
                                  __grid_constant__ const GLArray<GLPerWOperandSlot, kMaxPerWOperandSlots> slots,
                                  const GLLimbTables* __restrict__ limbs, double multiplier, size_t count,
                                  uint32_t log_n) {
    GL_GRID_DEPENDENCY_WAIT();
    const GLPerWOperandSlot slot = slots[blockIdx.y];
    const GLSModConst c = limbs[slot.limb].smod;
    const uint32_t n = 1u << log_n;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < count;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        double re, im;
        if (log_n) {
            const uint32_t y = uint32_t(i) & (n - 1), x = y ? n - y : 0;
            const size_t at = 2 * (size_t(x) * n + (uint32_t(i) >> log_n));
            const double a = load(payload, at), b = load(payload, at + 1);
            re = x ? -b : a, im = x ? -a : -b;
        } else {
            re = load(payload, 2 * i), im = load(payload, 2 * i + 1);
        }
        const int64_t real = llround(re * multiplier), imag = llround(im * multiplier);
        slot.u[i] = packed_encode_split(real, imag, slot.fold_bits, 0, slot.i_root_r2, c);
        slot.v[i] = packed_encode_split(real, imag, slot.fold_bits, 1, slot.i_root_r2, c);
    }
}

__global__ void gl_per_w_block_operand_kernel(
    const float* __restrict__ tiles, const float* __restrict__ selectors, uint32_t blocks,
    __grid_constant__ const GLArray<GLPerWOperandSlot, kMaxPerWOperandSlots> slots, uint32_t slot_count,
    const GLLimbTables* __restrict__ limbs, double multiplier, uint32_t n, uint32_t phi, uint32_t run) {
    GL_GRID_DEPENDENCY_WAIT();
    extern __shared__ float staged[];
    for (uint32_t i = threadIdx.x; i < 2 * blocks * phi; i += blockDim.x) staged[i] = selectors[i];
    __syncthreads();
    const uint32_t entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= n * n) return;
    const uint32_t k = entry / n, c = entry - k * n;
    float tr[kMaxOperandBlocks], ti[kMaxOperandBlocks];
    for (uint32_t b = 0; b < blocks; ++b) {
        tr[b] = load(tiles, 2 * (static_cast<size_t>(b) * n * n + entry));
        ti[b] = load(tiles, 2 * (static_cast<size_t>(b) * n * n + entry) + 1);
    }
    for (uint32_t w = blockIdx.y * run; w < min((blockIdx.y + 1) * run, phi); ++w) {
        float re = 0.0f, im = 0.0f;
        for (uint32_t b = 0; b < blocks; ++b) {
            const float sr = staged[2 * (b * phi + w)], si = staged[2 * (b * phi + w) + 1];
            re += tr[b] * sr - ti[b] * si;
            im += tr[b] * si + ti[b] * sr;
        }
        const int64_t real = llround(static_cast<double>(re) * multiplier);
        const int64_t imag = llround(static_cast<double>(im) * multiplier);
        const size_t i = (static_cast<size_t>(k) * phi + w) * n + c;
        for (uint32_t s = 0; s < slot_count; ++s) {
            const GLPerWOperandSlot& slot = slots[s];
            const GLSModConst cs = limbs[slot.limb].smod;
            slot.u[i] = packed_encode_split(real, imag, slot.fold_bits, 0, slot.i_root_r2, cs);
            slot.v[i] = packed_encode_split(real, imag, slot.fold_bits, 1, slot.i_root_r2, cs);
        }
    }
}

__global__ void gl_factored_operand_kernel(const float* __restrict__ left, const float* __restrict__ right,
                                           float* __restrict__ out, uint32_t n, uint32_t rank) {
    GL_GRID_DEPENDENCY_WAIT();
    const uint32_t k = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    double re = 0.0, im = 0.0;
    for (uint32_t i = 0; i < rank; ++i) {
        const size_t l = 2 * (static_cast<size_t>(k) * rank + i), r = 2 * (static_cast<size_t>(i) * n + c);
        const double lr = left[l], li = left[l + 1], rr = right[r], ri = right[r + 1];
        re += lr * rr - li * ri;
        im += lr * ri + li * rr;
    }
    out[2 * (static_cast<size_t>(k) * n + c)] = static_cast<float>(re);
    out[2 * (static_cast<size_t>(k) * n + c) + 1] = static_cast<float>(im);
}

}  // namespace

void launch_factored_operand(const float* left, const float* right, float* out, uint32_t n, uint32_t rank) {
    gl_factored_operand_kernel<<<dim3((n + 255) / 256, n), 256>>>(left, right, out, n, rank);
    GL_CUDA_CHECK_LAST();
}

void launch_per_w_block_operand(const float* tiles, const float* selectors, uint32_t blocks,
                                const GLArray<GLPerWOperandSlot, kMaxPerWOperandSlots>& slots, uint32_t slot_count,
                                const GLLimbTables* limbs, double multiplier, uint32_t n, uint32_t phi) {
    gl_device_check(blocks > 0 && blocks <= kMaxOperandBlocks && slot_count <= kMaxPerWOperandSlots,
                    "per-W block operand: invalid shape");
    constexpr uint32_t kRun = 16, kThreads = 256;
    const dim3 grid((n * n + kThreads - 1) / kThreads, (phi + kRun - 1) / kRun);
    const size_t shared = 2 * blocks * phi * sizeof(float);
    gl_per_w_block_operand_kernel<<<grid, kThreads, shared>>>(tiles, selectors, blocks, slots, slot_count, limbs,
                                                              multiplier, n, phi, kRun);
    GL_CUDA_CHECK_LAST();
}

void launch_matmul(const GLArray<GLMatmulPlane, kMaxMatmulPlanes>& batch, int planes_in_launch,
                   const GLLimbTables* d_limbs, int row_count, int n, const uint32_t* w_src) {
    static const size_t shared = [] {
        int device = 0, bytes = 0;
        GL_CUDA_CHECK(cudaGetDevice(&device));
        GL_CUDA_CHECK(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        return static_cast<size_t>(bytes);
    }();
    // The first shape that fits the device's shared-memory opt-in.
    const auto fits = [&]<int N, int BM, int BN, int KS>() {
        if (n != N || shared < TcShape<N, BM, BN, KS>::kShared || row_count % BM) return false;
        launch_tc_shape<N, BM, BN, KS>(batch, planes_in_launch, d_limbs, row_count, w_src);
        return true;
    };
    gl_device_check(fits.template operator()<128, 128, 16, 1>() || fits.template operator()<256, 128, 8, 1>() ||
                    fits.template operator()<256, 64, 8, 2>(), "PCMM: no tensor-core GEMM shape fits");
}

namespace {

constexpr int kCgemmTile = 64, kCgemmDepth = 16;
// Batch z: c_z = a_z b_z, row-major complex FP32 (rows x depth)(depth x cols); a zero stride shares an operand.
__global__ __launch_bounds__(256) void cgemm_kernel(const float2* __restrict__ a, const float2* __restrict__ b,
                                                    float2* __restrict__ c, int rows, int cols, int depth,
                                                    size_t a_stride, size_t b_stride, size_t c_stride) {
    GL_GRID_DEPENDENCY_WAIT();
    __shared__ float2 as[kCgemmDepth][kCgemmTile], bs[kCgemmDepth][kCgemmTile];
    a += blockIdx.z * a_stride;
    b += blockIdx.z * b_stride;
    c += blockIdx.z * c_stride;
    const int t = static_cast<int>(threadIdx.x), tr = t / 16, tc = t % 16;
    const int row0 = static_cast<int>(blockIdx.y) * kCgemmTile, col0 = static_cast<int>(blockIdx.x) * kCgemmTile;
    float2 acc[4][4] = {};
    for (int k0 = 0; k0 < depth; k0 += kCgemmDepth) {
        for (int i = t; i < kCgemmTile * kCgemmDepth; i += 256) {
            const int k = i % kCgemmDepth, r = i / kCgemmDepth;
            as[k][r] = row0 + r < rows ? a[size_t(row0 + r) * depth + k0 + k] : float2{0.f, 0.f};
            const int kb = i / kCgemmTile, cb = i % kCgemmTile;
            bs[kb][cb] = col0 + cb < cols ? b[size_t(k0 + kb) * cols + col0 + cb] : float2{0.f, 0.f};
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kCgemmDepth; ++k) {
            float2 a[4], bv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = as[k][tr * 4 + i], bv[i] = bs[k][tc * 4 + i];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j].x = fmaf(a[i].x, bv[j].x, fmaf(-a[i].y, bv[j].y, acc[i][j].x));
                    acc[i][j].y = fmaf(a[i].x, bv[j].y, fmaf(a[i].y, bv[j].x, acc[i][j].y));
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = row0 + tr * 4 + i, col = col0 + tc * 4 + j;
            if (r < rows && col < cols) c[size_t(r) * cols + col] = acc[i][j];
        }
}

#include "math/ntt/gl_rader_w_common.cuh"

constexpr int kWDotLanes = 16, kWDotStride = 17;

__device__ __forceinline__ int w_out_row(int g, int t0, int half) {
    const int bb = g + 16 * t0;
    return bb == 0 ? (half ? 128 : 0) : (half ? 128 - bb : kPhi - bb);
}

struct WDotStoreOp {
    const int32_t* b;
    const int32_t* a;
    size_t off;
    int32_t* acc_b;
    int32_t* acc_a;
    __device__ __forceinline__ void operator()(int row, int t0, int half, int32_t value, const GLSModConst& c) const {
        const size_t at = off + size_t(row) * 128;
        acc_b[t0 + 8 * half] = cnorm(acc_b[t0 + 8 * half] + smul(__ldg(b + at), value, c.q, c.q_inv), c.q);
        acc_a[t0 + 8 * half] = cnorm(acc_a[t0 + 8 * half] + smul(__ldg(a + at), value, c.q, c.q_inv), c.q);
    }
};

constexpr int kWDotGroups = 4;

__global__ __launch_bounds__(16 * kWDotLanes)
void w_dot_kernel(__grid_constant__ const GLWDotPlanes planes, int terms, int first,
                  const GLLimbTables* __restrict__ tables, int32_t* __restrict__ partial, uint32_t limbs) {
    GL_GRID_DEPENDENCY_WAIT();
    __shared__ int32_t S[kPhi][kWDotStride];
    constexpr size_t elems = size_t(kPhi) * 128;
    const int j = int(threadIdx.x % kWDotLanes), g = int(threadIdx.x / kWDotLanes);
    const unsigned group = blockIdx.y / 2, part = blockIdx.y % 2, z = blockIdx.z;
    const GLLimbTables& lt = tables[planes.limb[z]];
    const size_t off = size_t(blockIdx.x) * kWDotLanes + j;
    int32_t acc_b[16] = {}, acc_a[16] = {};
    const int per = (terms + kWDotGroups - 1) / kWDotGroups;
    for (int k = int(group) * per; k < min(terms, int(group + 1) * per); ++k) {
        const int32_t* const pt = planes.pt + ((size_t(first + k) * limbs + z) * 2 + part) * elems + off;
        rader256_forward_apply<kWDotStride, false>(
            pt, 128, &S[0][0], lt.rader, j, g, lt.smod, GLWStreamingLoadOp{},
            WDotStoreOp{planes.b[k][z] + part * elems, planes.a[k][z] + part * elems, off, acc_b, acc_a});
        __syncthreads();  // the next term's transform rewrites S
    }
    int32_t* const out = partial + ((size_t(group) * limbs + z) * 2 + part) * 2 * elems;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const size_t at = off + size_t(w_out_row(g, s & 7, s >> 3)) * 128;
        out[at] = acc_b[s];
        out[elems + at] = acc_a[s];
    }
}

__global__ void w_dot_reduce_kernel(__grid_constant__ const GLWDotPlanes planes, const GLLimbTables* __restrict__ tables,
                                    const int32_t* __restrict__ partial, uint32_t limbs, bool accumulate) {
    constexpr size_t elems = size_t(kPhi) * 128;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned part = blockIdx.y, z = blockIdx.z;
    const int32_t q = tables[planes.limb[z]].smod.q;
    for (int comp = 0; comp < 2; ++comp) {
        int32_t* const out = (comp ? planes.out_a[z] : planes.out_b[z]) + part * elems + i;
        int32_t sum = accumulate ? *out : 0;
#pragma unroll
        for (int group = 0; group < kWDotGroups; ++group)
            sum = cnorm(sum + partial[((size_t(group) * limbs + z) * 2 + part) * 2 * elems + comp * elems + i], q);
        *out = sum;
    }
}

constexpr int kEncodeN = 128, kEncodeLanes = 8, kEncodeLines = 8;

__global__ __launch_bounds__(2 * kEncodeLanes * kEncodeLines)
void residues_x_kernel(const float2* __restrict__ coefficients,
                       __grid_constant__ const GLArray<GLGatheredPlane, kMaxGatheredPlanes> batch,
                       const GLLimbTables* __restrict__ limbs, float scale, uint32_t phi) {
    GL_GRID_DEPENDENCY_WAIT();
    constexpr int N = kEncodeN, G = kEncodeLanes, E = N / G, LINES = kEncodeLines;
    __shared__ int32_t tiles[2][LINES][N + G];
    const unsigned part = threadIdx.x / (G * LINES), local = threadIdx.x - part * (G * LINES);
    const int line = int(local / G), grp = int(local % G), w = int(blockIdx.x) * LINES + line;
    const GLGatheredPlane plane = batch[blockIdx.y];
    const GLLimbTables& lt = limbs[plane.limb];
    const GLSModConst& c = lt.smod;
    const float2* const p = coefficients + (size_t(plane.plaintext) * phi + w) * N;
    int32_t v[E];
#pragma unroll
    for (int t = 0; t < E; ++t) {
        const float2 x = p[grp + G * t];  // FP32 like the transform: its 24 bits hold the coefficients' precision
        int64_t re = __float2ll_rn(x.x * scale), im = __float2ll_rn(x.y * scale);
        if (plane.fold_bits) re = packed_center_pow2(re, plane.fold_bits), im = packed_center_pow2(im, plane.fold_bits);
        const int32_t r = smul(packed_reduce_centered(re, c), c.r2, c);
        const int32_t ii = smul(smul(packed_reduce_centered(im, c), c.r2, c), lt.i_root, c);
        v[t] = cnorm(part ? r - ii : r + ii, c.q);
    }
    gl_x_fwd_line<N, G>(tiles[part][line], grp, (part ? lt.x_minus : lt.x_plus).fwd, c.q, c.q_inv, v);
    int32_t* const out = plane.out + (part * size_t(phi) + w) * N;
#pragma unroll
    for (int t = 0; t < E; ++t) out[grp + G * t] = cnorm(v[t], c.q);
}

}  // namespace

void launch_column_transforms(const void* u, const void* txt, const void* mw, void* stage, void* out, uint32_t count,
                              uint32_t n, uint32_t phi, uint32_t columns) {
    const auto tiles = [](uint32_t size) { return (size + kCgemmTile - 1) / kCgemmTile; };
    cgemm_kernel<<<dim3(tiles(n), tiles(columns), count), 256>>>(static_cast<const float2*>(u),
        static_cast<const float2*>(txt), static_cast<float2*>(stage), int(columns), int(n), int(n), size_t(columns) * n,
        0, size_t(columns) * n);
    GL_CUDA_CHECK_LAST();
    cgemm_kernel<<<dim3(tiles(n), tiles(phi), count), 256>>>(static_cast<const float2*>(mw),
        static_cast<const float2*>(stage), static_cast<float2*>(out), int(phi), int(n), int(columns), 0,
        size_t(columns) * n, size_t(phi) * n);
    GL_CUDA_CHECK_LAST();
}

void launch_w_dot(const GLWDotPlanes& planes, int terms, int first, int limbs, const GLLimbTables* tables, uint32_t n,
                  bool accumulate) {
    gl_device_require(n == 128 && terms >= 1 && terms <= kWDotTerms && limbs >= 1 && limbs <= kWDotLimbs,
                      "W product: n = 128, 1 .. 64 terms and 1 .. 20 limbs");
    const size_t elems = size_t(kPhi) * n;
    const GLDeviceBuffer partial =
        gl_device_make_buffer(kWDotGroups * size_t(limbs) * 4 * elems * sizeof(int32_t), nullptr);
    w_dot_kernel<<<dim3(n / kWDotLanes, 2 * kWDotGroups, unsigned(limbs)), 16 * kWDotLanes>>>(
        planes, terms, first, tables, static_cast<int32_t*>(partial.get()), uint32_t(limbs));
    GL_CUDA_CHECK_LAST();
    w_dot_reduce_kernel<<<dim3(unsigned(elems / 256), 2, unsigned(limbs)), 256>>>(
        planes, tables, static_cast<const int32_t*>(partial.get()), uint32_t(limbs), accumulate);
    GL_CUDA_CHECK_LAST();
}

void launch_residues_x(const void* coefficients, const GLGatheredPlane* planes, size_t count, const GLLimbTables* limbs,
                       double multiplier, uint32_t n, uint32_t phi) {
    gl_device_require(n == kEncodeN && phi % kEncodeLines == 0, "column encode: n = 128, the lines tiling phi");
    gl_device_for_each_batch<GLGatheredPlane, kMaxGatheredPlanes>({planes, count}, [&](const auto& batch, int take) {
        residues_x_kernel<<<dim3(phi / kEncodeLines, unsigned(take)), 2 * kEncodeLanes * kEncodeLines>>>(
            static_cast<const float2*>(coefficients), batch, limbs, float(multiplier), phi);
        GL_CUDA_CHECK_LAST();
    });
}

void launch_operand(const void* payload, bool fp32,
                    const GLArray<GLPerWOperandSlot, kMaxPerWOperandSlots>& slots, uint32_t slot_count,
                    const GLLimbTables* limbs, double multiplier, size_t count, uint32_t log_n) {
    const dim3 grid(static_cast<unsigned>(std::min<size_t>((count + 255) / 256, 4096)), slot_count);
    if (fp32)
        gl_operand_kernel<<<grid, 256>>>(static_cast<const float*>(payload), slots, limbs, multiplier, count, log_n);
    else
        gl_operand_kernel<<<grid, 256>>>(static_cast<const double*>(payload), slots, limbs, multiplier, count, log_n);
    GL_CUDA_CHECK_LAST();
}

}  // namespace cuda_gl
