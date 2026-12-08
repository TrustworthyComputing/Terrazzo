// The W BSGS baby kernel: the B - 1 baby rotation keymults with the scalar-diagonal sums on one ModUp.
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "math/modular/smod.cuh"
#include "math/ntt/gl_ntt_device_tables.hpp"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"

namespace cuda_gl {
namespace {

constexpr size_t kWBsgsMaxTargets = 128;
// A key row is 32 / Y_W words, so 32 warps' rings take 48 KB in every shape.
template <int Y_W>
__host__ __device__ constexpr int gl_w_bsgs_stages() { return 2 * Y_W; }

// Centered products one Montgomery reduction takes while staying in int32 within one centering step of [-h, h]; at
// least 4 for every q < 2^31.
__device__ __forceinline__ int gl_mont_capacity(int32_t q) {
    const uint64_t h = static_cast<uint64_t>(q - 1) / 2;
    const uint64_t out = min(static_cast<uint64_t>(q), (uint64_t{1} << 31) - 2 - h);
    return static_cast<int>((out << 32) / (h * h));
}

__device__ __forceinline__ int32_t gl_load_shared(unsigned address) {
    int32_t value;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(value) : "r"(address));
    return value;
}

// Warps read each digit row a baby apart so later reads hit L1.
template <int BABY>
__host__ __device__ constexpr int gl_w_bsgs_cosets() { return BABY < 32 ? 1 : BABY % 4 == 0 ? 4 : BABY % 2 == 0 ? 2 : 1; }
template <int GIANTS>
__host__ __device__ constexpr int gl_w_bsgs_pass() { return GIANTS > 9 ? 8 : GIANTS; }

template <int PHI, int BABY, int Y_W, int DIGITS>
__host__ __device__ constexpr int gl_w_bsgs_shared_words() {
    constexpr int giants = PHI / BABY, warps = gl_w_bsgs_cosets<BABY>() * giants;
    constexpr int partials = warps * giants * 32;
    constexpr int rings = gl_w_bsgs_stages<Y_W>() * 2 * warps * DIGITS * (32 / Y_W);
    return ((PHI + 3) & ~3) +
        (gl_w_bsgs_pass<giants>() == giants ? (partials > rings ? partials : rings) : partials + rings);
}

// rot_r(ct)[w] = sum_d digit_d[w + r] key_{r,d}[w] (+ P b[w + r]) feeds every giant's register sums.
template <int N, int PHI, int BABY, int Y_W, int DIGITS>
__global__ __launch_bounds__(gl_w_bsgs_cosets<BABY>() * PHI / BABY * 32,
                             32 / (gl_w_bsgs_cosets<BABY>() * PHI / BABY))  // 32 warps per SM
void gl_w_bsgs_kernel(
    __grid_constant__ const GLArray<GLWBsgsTarget, kWBsgsMaxTargets> batch,
    const int32_t* __restrict__ materialized_key,
    size_t key_plane_words,
    size_t storage_qp,
    int storage_digit_count,
    uint32_t baby_key_storage_base,
    const GLLimbTables* __restrict__ limbs) {
    GL_GRID_DEPENDENCY_WAIT();
    constexpr int GIANTS = PHI / BABY;
    constexpr int COSETS = gl_w_bsgs_cosets<BABY>();
    constexpr int PASS = gl_w_bsgs_pass<GIANTS>();
    constexpr int X_W = 32 / Y_W;
    constexpr int STAGES = gl_w_bsgs_stages<Y_W>();
    constexpr int ROW_BYTES = 4 * X_W;
    constexpr int STAGE_BYTES = 2 * DIGITS * ROW_BYTES;  // [d][b, a][x]
    static_assert(GIANTS * BABY == PHI && BABY % COSETS == 0 && GIANTS % PASS == 0);
    static_assert(DIGITS >= 1 && DIGITS <= kGlKsMaxDigits);
    extern __shared__ int32_t shared[];
    int32_t* const diagonal = shared;  // [r][g]
    int32_t* const partial = diagonal + ((PHI + 3) & ~3);  // [c][g][h][lane]

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int h = warp % GIANTS;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    // Consecutive blocks take consecutive x of the same cosets, so the key rows stream from DRAM whole.
    const int w = static_cast<int>(blockIdx.x) / (N / X_W) * COSETS + warp / GIANTS + BABY * h;
    const int x0 = static_cast<int>(blockIdx.x) % (N / X_W) * X_W;
    const int y = static_cast<int>(blockIdx.y) * Y_W + lane / X_W;
    const GLWBsgsTarget& target = batch[blockIdx.z];
    const GLSModConst c = limbs[target.limb].smod;
    int32_t* const coset_partial = partial + warp / GIANTS * GIANTS * GIANTS * 32;
    const unsigned ring = static_cast<unsigned>(__cvta_generic_to_shared(
        partial + (PASS == GIANTS ? 0 : COSETS * GIANTS * GIANTS * 32))) + warp * STAGES * STAGE_BYTES;
    const unsigned key_read = ring + 4 * (lane % X_W);
    const unsigned chunk_write = ring + 16 * lane;

    for (int i = static_cast<int>(threadIdx.x); i < PHI; i += static_cast<int>(blockDim.x))
        diagonal[i % BABY * GIANTS + i / BABY] = __ldg(target.diagonals + i);
    __syncthreads();

    const auto reduce = [&](int64_t t) { return cnorm(smred(t, c.q, c.q_inv), c.q); };
    const int capacity = gl_mont_capacity(c.q);
    const int32_t p_mont = target.p_mont;
    const size_t row = static_cast<size_t>(y) * N * PHI + x0 + lane % X_W;
    const size_t index = row + static_cast<size_t>(w) * N;
    const size_t digit_stride = 4 * storage_qp * key_plane_words;
    const size_t rotation_stride = static_cast<size_t>(storage_digit_count) * digit_stride;
    constexpr int CHUNKS = 2 * DIGITS * X_W / 4, LANE_CHUNKS = (CHUNKS + 31) / 32;
    const int32_t* chunk[LANE_CHUNKS] = {};
#pragma unroll
    for (int k = 0; k < LANE_CHUNKS; ++k) {
        const int i = lane + 32 * k;
        if (i < CHUNKS)
            chunk[k] = materialized_key + static_cast<size_t>(w) * N + x0 + 4 * (i % (X_W / 4)) +
                i / (2 * X_W / 4) * digit_stride + i / (X_W / 4) % 2 * 2 * key_plane_words +
                (4 * (static_cast<size_t>(baby_key_storage_base) * storage_digit_count * storage_qp +
                      target.storage_pos) + target.part) * key_plane_words;
    }
    const int32_t* const own = target.own_b ? target.own_b + row : nullptr;
    const int32_t* source[DIGITS];
#pragma unroll
    for (int d = 0; d < DIGITS; ++d) source[d] = target.digit[d] + row;

    const auto issue = [&](int r) {
        if (r < BABY) {
            const unsigned slot = ((r - 1) & (STAGES - 1)) * STAGE_BYTES;
            const size_t rotation = static_cast<size_t>(r - 1) * rotation_stride;
#pragma unroll
            for (int k = 0; k < LANE_CHUNKS; ++k) {
                if (chunk[k]) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"(chunk_write + slot + 512 * k), "l"(chunk[k] + rotation));
                }
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    const auto load = [&](int r, int32_t (&value)[DIGITS + 1]) {
        const int wr = w + r;
        const uint32_t shift = static_cast<uint32_t>((PHI & (PHI - 1)) == 0 ? wr & (PHI - 1)
                                                     : wr < PHI ? wr : wr - PHI) * N;
        value[0] = own ? __ldg(own + shift) : 0;
#pragma unroll
        for (int d = 0; d < DIGITS; ++d) value[d + 1] = __ldg(source[d] + shift);
    };

#pragma unroll 1
    for (int pass = 0; pass < GIANTS / PASS; ++pass) {
#pragma unroll
        for (int r = 1; r < STAGES; ++r) issue(r);
        // Baby 0 is P ct at w.
        const int32_t vb0 = target.own_b ? reduce(mul_wide_s32(__ldg(target.own_b + index), p_mont)) : 0;
        const int32_t va0 = target.own_a ? reduce(mul_wide_s32(__ldg(target.own_a + index), p_mont)) : 0;
        int64_t acc_b[PASS], acc_a[PASS];
#pragma unroll
        for (int g = 0; g < PASS; ++g) {
            const int32_t d = diagonal[pass * PASS + g];
            acc_b[g] = mul_wide_s32(vb0, d);
            acc_a[g] = mul_wide_s32(va0, d);
        }
        int terms = 1;
        // b and the next two babies' digits are in flight (L2 hits under load take longer than one baby).
        int32_t next[DIGITS + 1], after[DIGITS + 1];
        load(1, next);
        load(2, after);
#pragma unroll 1
        for (int r = 1; r < BABY; ++r) {
            int32_t value[DIGITS + 1];
#pragma unroll
            for (int s = 0; s <= DIGITS; ++s) value[s] = next[s], next[s] = after[s];
            if (r + 2 < BABY) load(r + 2, after);
            asm volatile("cp.async.wait_group %0;\n\tbar.warp.sync -1;" :: "n"(STAGES - 2) : "memory");
            const unsigned slot = key_read + ((r - 1) & (STAGES - 1)) * STAGE_BYTES;
            // Split digits in (-p, p) times centered keys stay below 2^61, so int64 takes four products.
            int64_t baby_b = mul_wide_s32(value[0], p_mont), baby_a = 0;
            int32_t fold_b = 0, fold_a = 0;
#pragma unroll
            for (int d = 0; d < DIGITS; ++d) {
                baby_b += mul_wide_s32(value[d + 1], gl_load_shared(slot + 2 * d * ROW_BYTES));
                baby_a += mul_wide_s32(value[d + 1], gl_load_shared(slot + (2 * d + 1) * ROW_BYTES));
                if (d % 3 == 2 && d + 1 < DIGITS) {
                    fold_b = cnorm(fold_b + reduce(baby_b), c.q), fold_a = cnorm(fold_a + reduce(baby_a), c.q);
                    baby_b = baby_a = 0;
                }
            }
            // Baby r + STAGES - 1 reuses the slot only after every lane passes the next warp barrier.
            issue(r + STAGES - 1);
            const int32_t vb = DIGITS > 3 ? cnorm(fold_b + reduce(baby_b), c.q) : reduce(baby_b);
            const int32_t va = DIGITS > 3 ? cnorm(fold_a + reduce(baby_a), c.q) : reduce(baby_a);
            if (terms == capacity) {
#pragma unroll
                for (int g = 0; g < PASS; ++g) {
                    acc_b[g] = mul_wide_s32(reduce(acc_b[g]), c.one_mont);
                    acc_a[g] = mul_wide_s32(reduce(acc_a[g]), c.one_mont);
                }
                terms = 1;
            }
            ++terms;
            int32_t scale[PASS];
            if constexpr (PASS % 4 == 0) {
#pragma unroll
                for (int g = 0; g < PASS; g += 4) {
                    const int4 v = *reinterpret_cast<const int4*>(diagonal + r * GIANTS + pass * PASS + g);
                    scale[g] = v.x, scale[g + 1] = v.y, scale[g + 2] = v.z, scale[g + 3] = v.w;
                }
            } else {
#pragma unroll
                for (int g = 0; g < PASS; ++g) scale[g] = diagonal[r * GIANTS + pass * PASS + g];
            }
#pragma unroll
            for (int g = 0; g < PASS; ++g) {
                acc_b[g] += mul_wide_s32(vb, scale[g]);
                acc_a[g] += mul_wide_s32(va, scale[g]);
            }
        }
        asm volatile("cp.async.wait_group 0;\n\tbar.warp.sync -1;" ::: "memory");
        if constexpr (PASS == GIANTS) __syncthreads();  // the partials overwrite every warp's ring
#pragma unroll
        for (int g = 0; g < PASS; ++g) {
            const int giant = pass * PASS + g;
            const int32_t a = reduce(acc_a[g]);
            int32_t* const out = giant == 0 ? target.final_a + index : target.giant_a[giant - 1] + index;
            *out = target.accumulate ? cnorm(*out + a, c.q) : a;
            coset_partial[(giant * GIANTS + h) * 32 + lane] = reduce(acc_b[g]);
        }
    }
    __syncthreads();
    int32_t b = coset_partial[h * 32 + lane];
#pragma unroll
    for (int g = 1; g < GIANTS; ++g) b = cnorm(b + coset_partial[(g * GIANTS + (h + g) % GIANTS) * 32 + lane], c.q);
    target.final_b[index] = target.accumulate ? cnorm(target.final_b[index] + b, c.q) : b;
}

template <int N, int PHI, int BABY, int Y_W, int DIGITS>
void launch_w_bsgs_kernel(const GLArray<GLWBsgsTarget, kWBsgsMaxTargets>& batch, int target_count,
                          const GLWBsgsKeyView& key, const GLLimbTables* limbs, size_t tile_extent,
                          cudaStream_t stream) {
    constexpr size_t shared_bytes = gl_w_bsgs_shared_words<PHI, BABY, Y_W, DIGITS>() * sizeof(int32_t);
    static const bool attributes_set = [] {
        gl_device_smem_optin(gl_w_bsgs_kernel<N, PHI, BABY, Y_W, DIGITS>, shared_bytes);
        constexpr size_t blocks = std::max<size_t>(1, 32 / (gl_w_bsgs_cosets<BABY>() * PHI / BABY));
        int device = 0, per_sm = 0;
        GL_CUDA_CHECK(cudaGetDevice(&device));
        GL_CUDA_CHECK(cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
        GL_CUDA_CHECK(cudaFuncSetAttribute(gl_w_bsgs_kernel<N, PHI, BABY, Y_W, DIGITS>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            static_cast<int>(std::min<size_t>(100, (blocks * (shared_bytes + 1024) * 100 + per_sm - 1) / per_sm))));
        return true;
    }();
    (void)attributes_set;
    constexpr int cosets = gl_w_bsgs_cosets<BABY>();
    const dim3 grid(BABY / cosets * N / (32 / Y_W), static_cast<unsigned>(tile_extent / Y_W),
                    static_cast<unsigned>(target_count));
    gl_w_bsgs_kernel<N, PHI, BABY, Y_W, DIGITS><<<grid, cosets * PHI / BABY * 32, shared_bytes, stream>>>(
        batch, key.storage, key.plane_words, key.qp_count, static_cast<int>(key.digit_count),
        key.baby_key_storage_base, limbs);
}

}  // namespace

void launch_w_bsgs(const GLWBsgsTarget* targets, size_t target_count, const GLWBsgsKeyView& key,
                   const GLLimbTables* limbs, size_t active_digit_count, size_t tile_extent,
                   cudaStream_t stream, size_t n, size_t phi) {
    const auto run = [&]<int N, int PHI, int BABY>() {
        gl_device_for_each_batch<GLWBsgsTarget, kWBsgsMaxTargets>({targets, target_count},
                                                              [&](const auto& batch, int count) {
            gl_with_digit_count(active_digit_count, [&]<int D>() {
                if (tile_extent % 4 == 0) launch_w_bsgs_kernel<N, PHI, BABY, 4, D>(batch, count, key, limbs, tile_extent, stream);
                else launch_w_bsgs_kernel<N, PHI, BABY, 1, D>(batch, count, key, limbs, tile_extent, stream);
            });
            GL_CUDA_CHECK_LAST();
        });
    };
    if (n == 256 && phi == 126 && key.baby_step_count == 21) return run.template operator()<256, 126, 21>();
    if (n == 128 && phi == 256 && key.baby_step_count == 32) return run.template operator()<128, 256, 32>();
    if (n == 128 && phi == 256 && key.baby_step_count == 64) return run.template operator()<128, 256, 64>();
    gl_device_check(false, "W BSGS: no kernel for this ring and baby count");
}

}  // namespace cuda_gl
