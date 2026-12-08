#include <algorithm>
#include <cstddef>
#include <vector>
#include <cstdint>

#include "gl/context/gl_key_seed.hpp"
#include "math/modular/smod.cuh"
#include "math/ntt/gl_ntt_device_tables.hpp"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "operations/keyswitch/gl_keyswitch_device.cuh"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"

namespace cuda_gl {
namespace {
// The targets of D digits fill the 32 KB kernel parameter space.
template <int D>
inline constexpr size_t kGlKeyMultMaxTargets = 32500 / sizeof(GLKeyMultTargetT<D>);
template <int D>
using GLKeyMultBatch = GLArray<GLKeyMultTargetT<D>, kGlKeyMultMaxTargets<D>>;

template <class Target>
__device__ __forceinline__ int keymult_source_offset(
    const Target& tg, unsigned r, int slice_elems, unsigned n_shift) {
    if (tg.source_w_step == 0) return static_cast<int>(r);
    const unsigned phi = static_cast<unsigned>(slice_elems) >> n_shift;
    unsigned w = (r >> n_shift) + tg.source_w_step;
    if (w >= phi) w -= phi;
    return static_cast<int>((w << n_shift) | (r & ((1u << n_shift) - 1)));
}

template <class Target>
__device__ __forceinline__ int32_t keymult_source_value(
    const Target& tg,
    const GLSModConst& c,
    int d,
    int i,
    int source_i,
    int rhs_i) {
    const GLKeyMultDigit& digit = tg.digits[d];
    if (digit.product_lhs == nullptr) return __ldcs(digit.plane + source_i);
    const int32_t product = smul(digit.product_lhs[i], digit.product_rhs[rhs_i], c.q, c.q_inv);
    return digit.product_factor_mont == c.one_mont ? product
        : smul(product, digit.product_factor_mont, c.q, c.q_inv);
}

template <class Target>
__device__ __forceinline__ void keymult_store(
    const Target& tg,
    const GLSModConst& c,
    int i,
    int32_t cb,
    int32_t ca) {
    if (tg.add != 0u) {
        cb = cnorm(__ldcs(tg.out_b + i) + cb, c.q);
        ca = cnorm(__ldcs(tg.out_a + i) + ca, c.q);
    }
    tg.out_b[i] = cb;
    tg.out_a[i] = ca;
}

// A product's rhs repeats over Y with period rhs_y_mask + 1 (~0: no repeat).
template <int DIGITS>
__global__ void keymult_materialized_kernel(
    __grid_constant__ const GLKeyMultBatch<DIGITS> batch,
    const GLLimbTables* __restrict__ limbs,
    int slice_elems, uint32_t rhs_y_mask, int rows, unsigned n_shift) {
    GL_GRID_DEPENDENCY_WAIT();
    const int local_i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const auto& target = batch[blockIdx.z];
    const GLSModConst c = limbs[target.limb].smod;
    int32_t key_b[DIGITS];
#pragma unroll
    for (int d = 0; d < DIGITS; ++d) key_b[d] = local_i < slice_elems ? __ldcs(target.digits[d].key_b + local_i) : 0;
    if (local_i >= slice_elems) return;
    const int first = rows * blockIdx.y * slice_elems;
    const int base = first + local_i;
    const int key_index = local_i;
    const int source = first + keymult_source_offset(target, static_cast<unsigned>(local_i), slice_elems, n_shift);
    const auto rhs_of = [&](int row) {
        return static_cast<int>(((rows * blockIdx.y + row) & rhs_y_mask) * slice_elems) + local_i;
    };
    constexpr bool kWide = DIGITS == 2 || DIGITS == 3;  // centered keys, int32 sources: |dot| < 3 2^61
    using Accumulator = std::conditional_t<kWide, int64_t, int32_t>;
    Accumulator acc_b[4] = {}, acc_a[4] = {};
#pragma unroll
    for (int d = 0; d < DIGITS; ++d) {
        const int32_t key_a = __ldcs(target.digits[d].key_a + key_index);
#pragma unroll
        for (int row = 0; row < 4 && row < rows; ++row) {
            const int32_t value = keymult_source_value(
                target, c, d, base + row * slice_elems, source + row * slice_elems, rhs_of(row));
            if constexpr (kWide) {
                acc_b[row] += mul_wide_s32(value, key_b[d]);
                acc_a[row] += mul_wide_s32(value, key_a);
            } else {
                const int32_t product_b = smul(value, key_b[d], c.q, c.q_inv);
                const int32_t product_a = smul(value, key_a, c.q, c.q_inv);
                // Centered addends sum within (-q, q), which fits int32.
                acc_b[row] = d == 0 ? product_b : cnorm(acc_b[row] + product_b, c.q);
                acc_a[row] = d == 0 ? product_a : cnorm(acc_a[row] + product_a, c.q);
            }
        }
    }
#pragma unroll
    for (int row = 0; row < 4 && row < rows; ++row) {
        // For up to three products smred(dot) lies within 1.5 q, so one centering suffices.
        int32_t cb = kWide ? cnorm(smred(acc_b[row], c.q, c.q_inv), c.q) : acc_b[row];
        int32_t ca = kWide ? cnorm(smred(acc_a[row], c.q, c.q_inv), c.q) : acc_a[row];
        gl_keymult_add_direct(target, c, base + row * slice_elems, source + row * slice_elems, cb, ca,
                              rhs_of(row));
        keymult_store(target, c, base + row * slice_elems, cb, ca);
    }
}

template <int DIGITS>
__global__ __launch_bounds__(256, 3) void keymult_diagonal_kernel(
    __grid_constant__ const GLKeyMultBatch<DIGITS> batch,
    __grid_constant__ const GLKeySeedArgs seed,
    const GLLimbTables* __restrict__ limbs, int total, uint32_t first_tile) {
    GL_GRID_DEPENDENCY_WAIT();
    const int first = 16 * static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (first >= total) return;
    const auto& target = batch[blockIdx.z];
    const GLSModConst c = limbs[target.limb].smod;
    const auto quad = [&](const int32_t* plane, int j) {
        return __ldcs(reinterpret_cast<const int4*>(plane + first) + j);
    };
    int32_t acc_b[16], acc_a[16];
#pragma unroll 1
    for (int d = 0; d < DIGITS; ++d) {
        uint32_t key_a[16];
        gl_key_seed_expand_tile(seed.seed, kGlKeySeedFamilyGaloisDiagonal, target.seed_elem[d],
                                first_tile + static_cast<uint32_t>(first / 16), static_cast<uint32_t>(c.q), key_a,
                                static_cast<uint32_t>(c.mu >> 32));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int4 v = quad(target.digits[d].plane, j), k = quad(target.digits[d].key_b, j);
            const int32_t value[4] = {v.x, v.y, v.z, v.w}, key_b[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int s = 4 * j + e;
                const int32_t b = smul(value[e], key_b[e], c.q, c.q_inv);
                const int32_t a = smul(value[e], gl_key_seed_center(key_a[s], c.q), c.q, c.q_inv);
                acc_b[s] = d == 0 ? b : cnorm(acc_b[s] + b, c.q);
                acc_a[s] = d == 0 ? a : cnorm(acc_a[s] + a, c.q);
            }
        }
    }
    const auto fold = [&](int32_t (&acc)[16], const int32_t* plane, int32_t factor, int j) {
        if (plane == nullptr) return;
        const int4 v = quad(plane, j);
        const int32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 4; ++e)
            acc[4 * j + e] = cnorm(acc[4 * j + e] + (factor ? smul(w[e], factor, c.q, c.q_inv) : w[e]), c.q);
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        fold(acc_b, target.add ? target.out_b : nullptr, 0, j);
        fold(acc_a, target.add ? target.out_a : nullptr, 0, j);
        fold(acc_b, target.direct.l0, target.direct.p_mont, j);
        fold(acc_a, target.direct.l1, target.direct.p_mont, j);
        reinterpret_cast<int4*>(target.out_b + first)[j] =
            make_int4(acc_b[4 * j], acc_b[4 * j + 1], acc_b[4 * j + 2], acc_b[4 * j + 3]);
        reinterpret_cast<int4*>(target.out_a + first)[j] =
            make_int4(acc_a[4 * j], acc_a[4 * j + 1], acc_a[4 * j + 2], acc_a[4 * j + 3]);
    }
}

}  // namespace

void gl_device_keymult_launch(const std::vector<GLKeyMultTarget>& targets, int digit_count,
                              const GLLimbTables* limbs, size_t n, size_t phi, size_t extent, cudaStream_t stream,
                              uint32_t rhs_y_mask, const GLKeySeedArgs* diagonal_seed, uint32_t first_tile) {
    gl_device_check(!targets.empty() && extent != 0 && extent <= n && digit_count >= 1 &&
                     digit_count <= static_cast<int>(kGlKsMaxDigits),
        "cuda_gl: keymult requires K in [1,n] and one to kGlKsMaxDigits digits");
    for (const auto& target : targets)
        gl_device_check(target.source_w_step < phi && (n & (n - 1)) == 0, "cuda_gl: keymult W step or n out of range");
    const int slice_elems = static_cast<int>(n * phi), total = static_cast<int>(n * phi * extent);
    const int y_count = total / slice_elems;
    const int rows = rhs_y_mask != ~0u ? 1 : y_count % 4 == 0 ? 4 : y_count % 2 == 0 ? 2 : 1;
    gl_with_digit_count(static_cast<size_t>(digit_count), [&]<int DIGITS>() {
        std::vector<GLKeyMultTargetT<DIGITS>> packed(targets.size());
        for (size_t t = 0; t < targets.size(); ++t) {
            auto& out = packed[t];
            const GLKeyMultTarget& in = targets[t];
            std::copy(in.digits, in.digits + DIGITS, out.digits);
            std::copy(in.seed_elem, in.seed_elem + DIGITS, out.seed_elem);
            out.out_b = in.out_b, out.out_a = in.out_a, out.direct = in.direct;
            out.limb = in.limb, out.source_w_step = in.source_w_step, out.add = in.add;
        }
        gl_device_for_each_batch<GLKeyMultTargetT<DIGITS>, kGlKeyMultMaxTargets<DIGITS>>({packed.data(), packed.size()},
                                                                     [&](const auto& batch, int count) {
            if (diagonal_seed) {
                const dim3 grid(static_cast<unsigned>((total / 16 + 255) / 256), 1, static_cast<unsigned>(count));
                keymult_diagonal_kernel<DIGITS><<<grid, 256, 0, stream>>>(batch, *diagonal_seed, limbs, total, first_tile);
                GL_CUDA_CHECK_LAST();
                return;
            }
            const dim3 grid(static_cast<unsigned>((slice_elems + 255) / 256), y_count / rows,
                            static_cast<unsigned>(count));
            for (int t = 0; t < count; ++t)
                for (int d = 0; d < DIGITS; ++d)
                    gl_device_check(batch[t].digits[d].key_a != nullptr, "cuda_gl: keymult reads materialized a keys");
            keymult_materialized_kernel<DIGITS><<<grid, 256, 0, stream>>>(batch, limbs, slice_elems, rhs_y_mask, rows,
                static_cast<unsigned>(__builtin_ctzll(n)));
            GL_CUDA_CHECK_LAST();
        });
    });
}

}  // namespace cuda_gl
