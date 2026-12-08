#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"

#include <algorithm>
#include <array>
#include <type_traits>

#include "runtime/cuda_check.cuh"
#include "operations/keyswitch/gl_keyswitch_device.cuh"
#include "operations/keyswitch/gl_sprout_tail.cuh"

namespace cuda_gl {
namespace {

// int64 accumulation: certified rows (c qhat_r R) fit whole, else 8-source chunks (|x w| < 2^60) are each reduced.
constexpr int kChunk = 8;

// sum R^-1 mod p for |sum| < 2^63: the high word is first brought near zero by its float-estimated quotient.
__device__ __forceinline__ int32_t bconv_chunk_reduce(int64_t sum, int32_t p, uint32_t p_inv, float p_rcp) {
    int32_t hi = static_cast<int32_t>(sum >> 32);
    hi -= __float2int_rn(__int2float_rn(hi) * p_rcp) * p;
    const int32_t m = static_cast<int32_t>(static_cast<uint32_t>(sum) * p_inv);
    return hi - __mulhi(m, p);
}

template <bool kFinish>
using BconvFinish = GLArray<GLModDownEpilogue, kFinish ? 2 * kGlKsMaxQp * kGlModUpDigitBatchMax : 0>;

template <bool kCertified, bool kResplit, int kX, int kRows, bool kFinish, class Args, bool kExtra>
__global__ __launch_bounds__(256) void raw_bconv_blocked_kernel(
    __grid_constant__ const GLArray<Args, kGlModUpDigitBatchMax> ptrs,
    __grid_constant__ const GLArray<GLModUpPlan, kGlModUpDigitBatchMax> plans,
    __grid_constant__ const BconvFinish<kFinish> finish, const GLLimbTables* __restrict__ limbs) {
    GL_GRID_DEPENDENCY_WAIT();
    constexpr int kThreadsX = kX, kThreadsY = 256 / kX;
    constexpr int kTile = 2 * kThreadsX, kTargetsPerGroup = kRows * kThreadsY;
    extern __shared__ int4 smem[];
    const Args& io = ptrs[blockIdx.z];
    const GLModUpPlan& plan = plans[blockIdx.z];
    constexpr bool kSprout = requires { io.shadow_count; };
    constexpr bool kTail = requires { io.sprout; };
    const int alpha = plan.alpha, n = alpha + (kExtra ? io.extra : 0), k_out = plan.k_out;
    bool fold_y = false;
    if constexpr (kSprout && kExtra) fold_y = io.fold.shadow_count != 0;
    const int loaded = kTail ? alpha : n - fold_y;
    constexpr bool kSingle = kX < 64 || kRows != 3;
    const int groups = kSingle ? 1 : (k_out + kTargetsPerGroup - 1) / kTargetsPerGroup;
    int4* const rows = smem;  // [groups * kThreadsY][n]: kRows weights, zero padding
    int32_t* const stage = reinterpret_cast<int32_t*>(rows + groups * kThreadsY * n);  // [n][kTile][re, im]
    const size_t row_base = static_cast<size_t>(blockIdx.x) * kTile;
    const unsigned flat = threadIdx.x + threadIdx.y * kThreadsX;
    const int32_t* const table = kCertified ? plan.qhat_rc : plan.qhat_r;
    for (int row_group = threadIdx.y; row_group < groups * kThreadsY; row_group += kThreadsY)
        for (int i = threadIdx.x; i < n; i += kThreadsX) {
            const int t = row_group * kRows;
            const auto weight = [&](int r) -> int32_t {
                if (t + r >= k_out) return 0;
                if constexpr (kExtra) if (i >= alpha) return plan.extra_w[(t + r) * plan.extra + i - alpha];
                return table[(t + r) * alpha + i];
            };
            rows[row_group * n + i] = make_int4(weight(0), kRows > 1 ? weight(1) : 0,
                                                  kRows > 2 ? weight(2) : 0, kRows > 3 ? weight(3) : 0);
        }
    // re = (u + v) / 2 qhat^-1, im = (u - v) / 2i qhat^-1.
    constexpr int kAhead = kRows == 4 ? 2 : 4, kThreads = kThreadsX * kThreadsY;
    const unsigned items = static_cast<unsigned>(loaded) * (kTile / 4);
    for (unsigned first = flat; first < items; first += kAhead * kThreads) {
        int4 u[kAhead], v[kAhead];
#pragma unroll
        for (int a = 0; a < kAhead; ++a) {
            const unsigned item = first + a * kThreads, i = item / (kTile / 4), c4 = (item % (kTile / 4)) * 4;
            if (item >= items) break;
            u[a] = __ldcs(reinterpret_cast<const int4*>(io.src_u[i] + row_base + c4));
            v[a] = __ldcs(reinterpret_cast<const int4*>(io.src_v[i] + row_base + c4));
        }
#pragma unroll
        for (int a = 0; a < kAhead; ++a) {
            const unsigned item = first + a * kThreads, i = item / (kTile / 4), c4 = (item % (kTile / 4)) * 4;
            if (item >= items) break;
            if constexpr (kExtra) if (i >= static_cast<unsigned>(alpha)) {
                *reinterpret_cast<int4*>(stage + i * (2 * kTile) + 2 * c4) = make_int4(u[a].x, v[a].x, u[a].y, v[a].y);
                *reinterpret_cast<int4*>(stage + i * (2 * kTile) + 2 * c4 + 4) = make_int4(u[a].z, v[a].z, u[a].w, v[a].w);
                continue;
            }
            const GLBConvSrc c = plan.bconv_src[i];
            const auto re = [&](int32_t x, int32_t y) { return smul(x + y, c.inv_two, c.q, c.q_inv); };
            const auto im = [&](int32_t x, int32_t y) { return smul(x - y, c.inv_two_i, c.q, c.q_inv); };
            *reinterpret_cast<int4*>(stage + i * (2 * kTile) + 2 * c4) =
                make_int4(re(u[a].x, v[a].x), im(u[a].x, v[a].x), re(u[a].y, v[a].y), im(u[a].y, v[a].y));
            *reinterpret_cast<int4*>(stage + i * (2 * kTile) + 2 * c4 + 4) =
                make_int4(re(u[a].z, v[a].z), im(u[a].z, v[a].z), re(u[a].w, v[a].w), im(u[a].w, v[a].w));
        }
    }
    if constexpr (kSprout && kExtra) if (fold_y && flat < kTile) {
        const int2 y = gl_shadow_scale_pair(gl_sprout_fold_element(io.fold_u, io.fold_v, io.fold, row_base + flat),
                                            io.inv_u, io.fold.mask);
        stage[alpha * (2 * kTile) + 2 * flat] = y.x;
        stage[alpha * (2 * kTile) + 2 * flat + 1] = y.y;
    }
    __syncthreads();
    const auto staged = [&](int i) { return make_int2(stage[i * (2 * kTile) + 2 * flat], stage[i * (2 * kTile) + 2 * flat + 1]); };
    if constexpr (kTail) {
        const GLSproutModDownArgs& sp = io.sprout;
        const int comp = io.comp, drops = sp.drop_count, shrink_bits = sp.shrink_bits;
        int32_t* const sprout_halves = stage + n * (2 * kTile);
        const int coefficient = static_cast<int>(flat % kTile), half = static_cast<int>(flat / kTile);
        const size_t idx = row_base + coefficient;
        if (half < 2) {
            uint32_t correction = 0;
            int64_t acc[kGlMaxDrops] = {};
            // Uncertified drop rows take their plain weights and fold every kChunk sources, as the main sum does.
            const bool fold = io.drop_plan.qhat_rc == nullptr;
            const int32_t* const drop_rows = fold ? io.drop_plan.qhat_r : io.drop_plan.qhat_rc;
            int32_t total[kGlMaxDrops] = {};
            const auto fold_drops = [&] {
#pragma unroll
                for (int d = 0; d < kGlMaxDrops; ++d) if (d < drops) {
                    const GLBConvDst dst = io.drop_plan.bconv_dst[sp.drop_pos[d]];
                    total[d] = cnorm(total[d] + cnorm(bconv_chunk_reduce(acc[d], dst.p, dst.p_inv, dst.p_rcp), dst.p), dst.p);
                    acc[d] = 0;
                }
            };
#pragma unroll 2
            for (int i = 0; i < alpha; ++i) {
                const int32_t x = stage[i * (2 * kTile) + 2 * coefficient + half];
                correction += static_cast<uint32_t>(x) * static_cast<uint32_t>(sp.phat_mod_sprout[i]);
#pragma unroll
                for (int d = 0; d < kGlMaxDrops; ++d) if (d < drops)
                    acc[d] += static_cast<int64_t>(x) * __ldg(drop_rows + static_cast<size_t>(sp.drop_pos[d]) * alpha + i);
                if (fold && (i & (kChunk - 1)) == kChunk - 1) fold_drops();
            }
            if (fold) fold_drops();
            int32_t correction_q[kGlMaxDrops] = {};
#pragma unroll
            for (int d = 0; d < kGlMaxDrops; ++d) if (d < drops) {
                const GLBConvDst dst = io.drop_plan.bconv_dst[sp.drop_pos[d]];
                const int32_t r = fold ? total[d] : bconv_chunk_reduce(acc[d], dst.p, dst.p_inv, dst.p_rcp);
                correction_q[d] = dst.f != 0 ? smul(r, dst.f, dst.p, dst.p_inv) : cnorm(r, dst.p);
            }
            int32_t dropped[kGlMaxDrops], shrink, sprout;
            gl_sprout_rational_rescale(sp, comp, idx, half, correction, correction_q, drops, shrink_bits,
                                       dropped, shrink, sprout);
#pragma unroll
            for (int d = 0; d < kGlMaxDrops; ++d) if (d < drops)
                stage[(alpha + d) * (2 * kTile) + 2 * coefficient + half] = dropped[d];
            if (shrink_bits) stage[(alpha + drops) * (2 * kTile) + 2 * coefficient + half] = shrink;
            sprout_halves[half * kTile + coefficient] = sprout;
        }
        __syncthreads();
        if (half == 0 && (sp.mask_new >> shrink_bits))
            store_shadow_split(make_int2(sprout_halves[coefficient], sprout_halves[kTile + coefficient]),
                               sp.shadow_u[comp], sp.shadow_v[comp], sp.shadow_output_count, idx, sp.shadow_dst, limbs);
    }
    // Shadow targets: the bottom digit relifts g = y U, an upper digit the staged sources' CRT mod 2^sprout_bits.
    if constexpr (kSprout) if (io.shadow_count && flat < kTile) {
        uint2 digit = make_uint2(0, 0);
        if (kExtra && io.extra) {
            const int2 y = staged(alpha);
            gl_shadow_crt_add_pair(digit, y.x, y.y, io.u_mod_sprout);
        } else {
            for (int i = 0; i < alpha; ++i) {
                const int2 x = staged(i);
                gl_shadow_crt_add_pair(digit, x.x, x.y, io.dhat_mod_sprout[i]);
            }
        }
        store_shadow_split(gl_shadow_reduce_pair(digit, io.mask), io.sh_u, io.sh_v, io.shadow_count,
                           row_base + flat, io.sh_dst, limbs);
    }

    const int col = threadIdx.x * 4;
#pragma unroll 1
    for (int group = 0; group < groups; ++group) {
        const int target = group * kTargetsPerGroup + threadIdx.y * kRows;
        if (target >= k_out) continue;
        const int4* const row = rows + (group * kThreadsY + threadIdx.y) * n;
        int32_t total[kRows][4] = {};
        int64_t sum[kRows][4] = {};
        const auto mac = [&](int i) {
            const int4 x = *reinterpret_cast<const int4*>(stage + i * (2 * kTile) + col);
            const int4 w = row[i];
            const int32_t xs[4] = {x.x, x.y, x.z, x.w}, ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int k = 0; k < kRows; ++k)
#pragma unroll
                for (int l = 0; l < 4; ++l) sum[k][l] += static_cast<int64_t>(xs[l]) * ws[k];
        };
        const auto fold = [&] {
#pragma unroll
            for (int k = 0; k < kRows; ++k) {
                const GLBConvDst dst = plan.bconv_dst[min(target + k, k_out - 1)];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    total[k][l] = cnorm(total[k][l] + cnorm(bconv_chunk_reduce(sum[k][l], dst.p, dst.p_inv,
                                                                           dst.p_rcp), dst.p), dst.p);
                    sum[k][l] = 0;
                }
            }
        };
        if constexpr (kCertified && kSingle) {
#pragma unroll 4
            for (int i = 0; i < n; ++i) mac(i);
        } else {
            int start = 0;
#pragma unroll 1
            for (; start + kChunk <= n; start += kChunk) {
#pragma unroll
                for (int i = 0; i < kChunk; ++i) mac(start + i);
                if constexpr (!kCertified) fold();
            }
#pragma unroll
            for (int i = 0; i < kChunk - 1; ++i)
                if (start + i < n) mac(start + i);
            if constexpr (!kCertified) if (start < n) fold();
        }
#pragma unroll
        for (int k = 0; k < kRows; ++k) {
            if (target + k >= k_out) break;
            const GLBConvDst dst = plan.bconv_dst[target + k];
            const int32_t p = dst.p;
            const uint32_t p_inv = dst.p_inv;
            const auto scaled = [&](int32_t value, int32_t factor) {
                return factor != 0 ? smul(value, factor, p, p_inv) : cnorm(value, p);
            };
            int32_t re[2], im[2];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int32_t r = kCertified ? bconv_chunk_reduce(sum[k][2 * c], p, p_inv, dst.p_rcp) : total[k][2 * c];
                const int32_t i = kCertified ? bconv_chunk_reduce(sum[k][2 * c + 1], p, p_inv, dst.p_rcp)
                                             : total[k][2 * c + 1];
                re[c] = scaled(r, dst.f);
                im[c] = scaled(i, kResplit ? dst.f_i : dst.f);
                if constexpr (kResplit) {
                    const int32_t sum_uv = re[c] + im[c], difference = re[c] - im[c];
                    re[c] = sum_uv, im[c] = difference;
                }
            }
            const size_t at = row_base + col / 2;
            const auto store = [&](int half, int32_t* output, int32_t x, int32_t y) {
                if constexpr (kFinish) {
                    const auto& f = finish[2 * (blockIdx.z * kGlKsMaxQp + target + k) + half];
                    if (f.out) {
                        const int2 acc = f.acc ? *reinterpret_cast<const int2*>(f.acc + at) : make_int2(0, 0);
                        const int2 old = f.n_mont ? *reinterpret_cast<const int2*>(f.out + at) : make_int2(0, 0);
                        // Split corrections are lazy; centered before the subtraction to avoid overflow.
                        x = smul(acc.x - cnorm(x, p), f.m_mont, p, p_inv);
                        y = smul(acc.y - cnorm(y, p), f.m_mont, p, p_inv);
                        if (f.n_mont) {
                            x = cnorm(x + smul(old.x, f.n_mont, p, p_inv), p);
                            y = cnorm(y + smul(old.y, f.n_mont, p, p_inv), p);
                        }
                        output = f.out;
                    }
                }
                *reinterpret_cast<int2*>(output + at) = make_int2(x, y);
            };
            store(0, io.dst_u[target + k], re[0], re[1]);
            store(1, io.dst_v[target + k], im[0], im[1]);
        }
    }
}

}  // namespace

// Up to kGlModUpDigitBatchMax plans per launch; certified and chunked plans scale outputs differently, so a launch
// takes one kind.
template <bool kFinish, class Args>
void launch_bconv(std::span<const Args> ptrs, std::span<const GLModUpPlan> plans,
    const GLLimbTables* limbs, size_t elems, cudaStream_t stream, bool resplit,
    std::span<const GLModDownEpilogue> finishes) {
    constexpr bool plain = std::is_same_v<Args, GLBConvPtrs>, tail = requires { ptrs[0].sprout; };
    gl_device_check(!ptrs.empty() && ptrs.size() == plans.size() && limbs != nullptr && elems != 0 && elems % 128 == 0 &&
        (plain || (resplit && !kFinish)), "blocked BConv: invalid batch");
    using Kernel = void (*)(GLArray<Args, kGlModUpDigitBatchMax>, GLArray<GLModUpPlan, kGlModUpDigitBatchMax>,
                            BconvFinish<kFinish>, const GLLimbTables*);
    size_t finish_offset = 0;
    for (size_t b = 0, e; b < plans.size(); b = e) {
        const bool certified = plans[b].qhat_rc != nullptr;
        for (e = b + 1; e < plans.size() && e - b < kGlModUpDigitBatchMax && (plans[e].qhat_rc != nullptr) == certified;)
            ++e;
        int targets = 0;
        bool extra = false;
        for (size_t i = b; i < e; ++i) targets = std::max(targets, plans[i].k_out), extra |= ptrs[i].extra > 0;
        int threads_x = targets > 32 && targets <= 48 ? 16 : targets > 12 && targets <= 32 ? 32 : 64;
        int rows_per_thread = targets <= 4 ? 1 : targets <= 8 ? 2 : targets > 24 && targets <= 32 ? 4 : 3;
        if constexpr (tail) threads_x = 64, rows_per_thread = 3;
        const int tile = 2 * threads_x, threads_y = 256 / threads_x, targets_per_group = rows_per_thread * threads_y;
        GLArray<Args, kGlModUpDigitBatchMax> io{};
        GLArray<GLModUpPlan, kGlModUpDigitBatchMax> plan{};
        BconvFinish<kFinish> finish{};
        size_t shared = 0;
        for (size_t i = b; i < e; ++i) {
            const GLModUpPlan& p = plans[i];
            const size_t n = p.alpha + ptrs[i].extra;
            gl_device_check(p.qhat_r != nullptr && p.alpha > 0 && p.k_out > 0 && p.k_out <= static_cast<int>(kGlKsMaxQp) &&
                ptrs[i].extra >= 0 && ptrs[i].extra <= p.extra && (ptrs[i].extra == 0 || (!plain && p.extra_w)) &&
                n <= kGlKsMaxSrc, "blocked BConv: invalid plan or extra rows");
            io[i - b] = ptrs[i], plan[i - b] = p;
            if constexpr (kFinish) {
                std::copy_n(finishes.begin() + finish_offset, 2 * p.k_out, finish.data() + 2 * (i - b) * kGlKsMaxQp);
                finish_offset += 2 * p.k_out;
            }
            const size_t groups = (p.k_out + targets_per_group - 1) / targets_per_group;
            shared = std::max(shared, groups * threads_y * n * sizeof(int4) + (n + tail) * 2 * tile * sizeof(int32_t));
        }
        const auto pick = [&]<int X, int R>() -> Kernel {
            const auto with = [&]<bool S, bool E>() -> Kernel {
                return certified ? raw_bconv_blocked_kernel<true, S, X, R, kFinish, Args, E>
                                 : raw_bconv_blocked_kernel<false, S, X, R, kFinish, Args, E>;
            };
            if constexpr (kFinish) return with.template operator()<true, false>();
            else if constexpr (plain) return resplit ? with.template operator()<true, false>() : with.template operator()<false, false>();
            else return extra ? with.template operator()<true, true>() : with.template operator()<true, false>();
        };
        const Kernel kernel = [&]() -> Kernel {
            if constexpr (tail) return pick.template operator()<64, 3>();
            else return rows_per_thread == 1 ? pick.template operator()<64, 1>()
                : rows_per_thread == 2 ? pick.template operator()<64, 2>()
                : rows_per_thread == 4 ? pick.template operator()<32, 4>()
                : threads_x == 16 ? pick.template operator()<16, 3>()
                : threads_x == 32 ? pick.template operator()<32, 3>() : pick.template operator()<64, 3>();
        }();
        kernel<<<dim3(static_cast<unsigned>(elems / tile), 1, static_cast<unsigned>(e - b)),
                 dim3(threads_x, threads_y), shared, stream>>>(io, plan, finish, limbs);
        GL_CUDA_CHECK_LAST();
    }
}

void launch_ks_bconv_blocked(std::span<const GLTailBConvArgs> ptrs, std::span<const GLModUpPlan> plans,
                             const GLLimbTables* limbs, size_t elems, cudaStream_t stream) {
    launch_bconv<false>(ptrs, plans, limbs, elems, stream, true, {});
}

void gl_device_modup_bconv_slice(const GLModUpDigitBatch& batch, size_t digit_count, const GLLimbTables* d_limbs,
                                 size_t elems, cudaStream_t stream) {
    gl_device_check(digit_count <= kGlModUpDigitBatchMax, "cuda_gl: ModUp takes a bounded digit batch");
    const std::span<const GLModUpFusedArgs> args(batch.args, digit_count);
    const std::span<const GLModUpPlan> plans(batch.plans, digit_count);
    // Sources stay split and untouched so every limb batch reads the same input.
    if (std::any_of(args.begin(), args.end(), [](const auto& a) { return a.extra != 0 || a.shadow_count != 0; }))
        return launch_bconv<false>(args, plans, d_limbs, elems, stream, true, {});
    std::array<GLBConvPtrs, kGlModUpDigitBatchMax> ptrs{};
    std::copy(args.begin(), args.end(), ptrs.begin());
    launch_bconv<false>(std::span<const GLBConvPtrs>(ptrs.data(), digit_count), plans, d_limbs, elems, stream, true, {});
}

void launch_ks_bconv_blocked(std::span<const GLBConvPtrs> ptrs, std::span<const GLModUpPlan> plans,
    const GLLimbTables* limbs, size_t elems, cudaStream_t stream, bool resplit,
    std::span<const GLModDownEpilogue> finish) {
    if (finish.empty()) launch_bconv<false>(ptrs, plans, limbs, elems, stream, resplit, finish);
    else {
        size_t count = 0;
        for (const auto& p : plans) count += 2 * p.k_out;
        gl_device_check(resplit && finish.size() == count, "BConv: invalid coefficient finish");
        launch_bconv<true>(ptrs, plans, limbs, elems, stream, true, finish);
    }
}

}  // namespace cuda_gl
