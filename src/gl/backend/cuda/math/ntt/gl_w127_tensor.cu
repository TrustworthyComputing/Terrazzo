#include "math/ntt/gl_w127_tensor.hpp"

#include <cuda_pipeline.h>

#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "math/ntt/gl_moddown_output.cuh"
#include "operations/bootstrap/gl_modraise.cuh"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"
#include "runtime/gl_device_fastdiv.hpp"
#include "runtime/gl_device_require.hpp"

namespace cuda_gl {
namespace {

constexpr int kPhi = 126, kH = 63;
constexpr int kMaxPlanes = 256;

// Rader with primitive root 3: forward input j reads coefficient 3^j, output m lands on slot -m.
struct Maps {
    uint8_t gather[kPhi], scatter[kPhi];
};
constexpr Maps make_maps(bool inverse) {
    Maps maps{};
    for (int j = 0, e = 1, f = 1; j < kPhi; ++j, e = e * 3 % 127, f = f * 85 % 127) {
        maps.gather[j] = uint8_t(inverse ? j : e);
        maps.scatter[j] = uint8_t(inverse ? f : (kPhi - j) % kPhi);
    }
    return maps;
}
__constant__ constexpr Maps c_maps[2] = {make_maps(false), make_maps(true)};

// Swizzled: conflict-free for the gather and the m16n8k32 B fragments.
__device__ __forceinline__ int swizzle(int c) { return ((c & 7) << 2) | ((c >> 3) & 3); }

// Balanced bytes of a centered residue: sum_l 2^(8l) b_l = v, b_l in [-128, 128).
__device__ __forceinline__ uint32_t pack(int32_t v) { return (uint32_t(v) + 0x80808080u) ^ 0x80808080u; }

// Warps 8..15 gather tile i and finish tile i - 2 while warps 0..7 multiply tile i - 1 (m16n8k32, 4 byte planes).
template <bool INVERSE, int FINISH>
using W127Desc = std::conditional_t<!INVERSE && FINISH == 6, GLCtSFinishTarget,
    std::conditional_t<(INVERSE ? FINISH == 2 : FINISH == 4), GLAffineRescalePlane,
                       std::conditional_t<INVERSE, GLWProductSource, GLModDownEpilogue>>>;
template <bool INVERSE, int FINISH>
constexpr size_t kW127Capacity = FINISH ? 32000 / (sizeof(GLPlaneRef) + sizeof(W127Desc<INVERSE, FINISH>)) : kMaxPlanes;

constexpr int kCols = 32, kThreads = 512, kRowPad = kCols + 8;
constexpr size_t kW127SharedBytes =
    2 * 2 * 4 * 128 * 8 + (2 * 2 * kCols * 64 + 2 * 2 * 64 * kRowPad + 3 * kCols + 3 * 256) * sizeof(int32_t);

template <bool INVERSE, int FINISH, size_t CAP = kW127Capacity<INVERSE, FINISH>>
__global__ void __launch_bounds__(kThreads, 1) w127_kernel(__grid_constant__ const GLArray<GLPlaneRef, CAP> batch,
    __grid_constant__ const GLArray<W127Desc<INVERSE, FINISH>, FINISH ? CAP : 0> fin,
    const GLLimbTables* __restrict__ limbs, int n, GLFastDiv order, int tiles, uint32_t rhs_y_mask) {
    GL_GRID_DEPENDENCY_WAIT();
    const Maps& maps = c_maps[INVERSE];
    extern __shared__ __align__(16) uint4 shared_words[];
    uint2 (*const tables)[2 * 4 * 128] = reinterpret_cast<uint2 (*)[2 * 4 * 128]>(shared_words);  // [buf][h][plane][x]
    uint32_t (*const W)[2][kCols * 64] = reinterpret_cast<uint32_t (*)[2][kCols * 64]>(tables + 2);  // [buf][h][c][j]
    int32_t (*const halves)[2][64][kRowPad] = reinterpret_cast<int32_t (*)[2][64][kRowPad]>(W + 2);  // [buf][h][m][c]
    int32_t (*const a0s)[kCols] = reinterpret_cast<int32_t (*)[kCols]>(halves + 2);  // [slot][c]: coefficient 0
    int32_t (*const sums)[256] = reinterpret_cast<int32_t (*)[256]>(a0s + 3);  // [slot][thread]: column sums
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = tid & 3;
    constexpr bool kPlanesFastest = !INVERSE && FINISH == 6;
    const unsigned row_shift = __ffs(n) - 1 - 5;
    const auto position = [&](int t) {
        return kPlanesFastest ? order.div(unsigned(t)) : unsigned(t) - order.div(unsigned(t)) * order.d;
    };
    const auto plane_of = [&](int t) {
        return int(kPlanesFastest ? unsigned(t) - order.div(unsigned(t)) * order.d : order.div(unsigned(t)));
    };
    const auto base_of = [&](int t) {
        const unsigned u = position(t);
        return (u >> row_shift) * kPhi * unsigned(n) + (u & ((1u << row_shift) - 1)) * kCols;
    };
    const int steps = blockIdx.x < tiles ? (tiles - blockIdx.x + gridDim.x - 1) / gridDim.x : 0;
    const int cw = warp - 8;
    for (int i = 0, slot = 0; i < steps + 2; ++i, slot = slot == 2 ? 0 : slot + 1) {
        if (warp >= 8) {
            const bool gathering = i < steps;
            const int t = blockIdx.x + i * gridDim.x, plane = gathering ? plane_of(t) : 0;
            const GLPlaneRef& d = batch[plane];
            const GLLimbTables& lt = limbs[d.limb];
            const GLSModConst c = lt.smod;
            const unsigned base = gathering ? base_of(t) + lane : 0;
            const auto row_of = [&](int k, int e) {
                const int j = cw + 8 * k;
                return j < kH ? int(maps.gather[j + e * kH]) : kPhi;
            };
            const auto fetch = [&](int row) {
                const unsigned at = base + unsigned(row < kPhi ? row : 0) * n;
                if constexpr (!INVERSE && FINISH == 6) {
                    const int64_t* quotient = reinterpret_cast<const int64_t*>(d.input);
                    return longlong2{quotient[at], quotient[size_t(n) * n * kPhi + at]};
                } else if constexpr (INVERSE && FINISH == 1) {
                    const auto& f = fin[plane];
                    const unsigned y = position(t) >> row_shift;
                    return int2{f.lhs[at], f.rhs[at - (y & ~rhs_y_mask) * kPhi * unsigned(n)]};
                } else if constexpr (INVERSE && FINISH == 2) {
                    return int32_t(0);
                } else {
                    return (d.input ? d.input : d.ptr)[at];
                }
            };
            const auto form = [&](const auto& raw) -> int32_t {
                if constexpr (!INVERSE && FINISH == 6) {
                    const auto& f = fin[plane];
                    return gl_mr_reduce_split(raw.x, raw.y, c.q, c.q_inv, f.r2, f.r3, f.i_root);
                } else if constexpr (INVERSE && FINISH == 1) {
                    const auto& f = fin[plane];
                    const int32_t v = smul(raw.x, raw.y, c.q, c.q_inv);
                    return f.factor_mont != c.one_mont ? smul(v, f.factor_mont, c.q, c.q_inv) : v;
                } else {
                    return cnorm(raw, c.q);
                }
            };
            constexpr int kBatch = !INVERSE && FINISH == 6 ? 2 : INVERSE && FINISH == 1 ? 4 : 8;
            using Raw = decltype(fetch(0));
            Raw raw[kBatch][2], raw0{};
            int32_t u[8][2];
            if (gathering) {
                for (int c = cw * 32 + lane; c < 2 * 4 * 128 / 2; c += 256)
                    __pipeline_memcpy_async(tables[i & 1] + 2 * c,
                        reinterpret_cast<const uint4*>(INVERSE ? lt.w127_inv : lt.w127_fwd) + c, 16);
                __pipeline_commit();
#pragma unroll
                for (int k = 0; k < kBatch; ++k)
#pragma unroll
                    for (int e = 0; e < 2; ++e) raw[k][e] = fetch(row_of(k, e));
                if (!INVERSE && cw == 0) raw0 = fetch(0);
            }
            if (i >= 2) {  // row m = h0 + h1, row m + 63 = h0 - h1
                const int t = blockIdx.x + (i - 2) * gridDim.x, plane = plane_of(t), done = slot == 2 ? 0 : slot + 1;
                const GLLimbTables& lt = limbs[batch[plane].limb];
                const int32_t q = lt.smod.q;
                const uint32_t q_inv = lt.smod.q_inv;
                const auto& hv = halves[i & 1];
                const unsigned base = base_of(t) + lane;
                const auto row_of_out = [&](int k, int e) {
                    const int m = cw + 8 * k;
                    return m == kH ? kPhi : int(maps.scatter[m + e * kH]);
                };
                const auto at_of = [&](int k, int e) { return base + unsigned(row_of_out(k, e)) * n; };
                const int32_t a0 = INVERSE ? cnorm(hv[0][0][lane] - hv[1][0][lane], q) : a0s[done][lane];
                int32_t v[8][2];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int m = cw + 8 * k;
                    const int32_t h0 = hv[0][m][lane], h1 = hv[1][m][lane];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int32_t y = e ? cnorm(h0 - h1, q) : cnorm(h0 + h1, q);
                        v[k][e] = INVERSE ? cnorm(y - a0, q) : cnorm(a0 + y, q);
                    }
                }
                int32_t* out = batch[plane].ptr;
                if constexpr (!INVERSE && (FINISH == 2 || FINISH == 4 || FINISH == 5)) {
                    const auto& f = fin[plane];
                    if (f.out != nullptr) {
                        out = f.out;
                        if constexpr (FINISH == 4) {
#pragma unroll
                            for (int k = 0; k < 8; ++k)
#pragma unroll
                                for (int e = 0; e < 2; ++e)
                                    v[k][e] = gl_moddown_finish(0, v[k][e], f.constant, f.m_mont, f.n_mont, q, q_inv);
                            for (unsigned term = 0; term < f.terms; ++term)
#pragma unroll
                                for (int k = 0; k < 8; ++k)
#pragma unroll
                                    for (int e = 0; e < 2; ++e)
                                        if (row_of_out(k, e) < kPhi)
                                            v[k][e] = cnorm(v[k][e] + smul(__ldcs(f.sources[term] + at_of(k, e)),
                                                                           f.scalars[term], q, q_inv), q);
                        } else {
                            int32_t acc[8][2] = {}, old[8][2] = {};
#pragma unroll
                            for (int k = 0; k < 8; ++k)
#pragma unroll
                                for (int e = 0; e < 2; ++e)
                                    if (row_of_out(k, e) < kPhi) {
                                        if constexpr (FINISH == 5) acc[k][e] = __ldcs(f.acc + at_of(k, e));
                                        if (f.n_mont != 0) old[k][e] = f.out[at_of(k, e)];
                                    }
#pragma unroll
                            for (int k = 0; k < 8; ++k)
#pragma unroll
                                for (int e = 0; e < 2; ++e)
                                    v[k][e] = gl_moddown_finish(acc[k][e], v[k][e], old[k][e], f.m_mont, f.n_mont, q, q_inv);
                            if (FINISH == 5 && f.output) {
#pragma unroll
                                for (int k = 0; k < 8; ++k)
#pragma unroll
                                    for (int e = 0; e < 2; ++e)
                                        if (row_of_out(k, e) < kPhi)
                                            gl_moddown_output<false>(*f.output, at_of(k, e), v[k][e],
                                                size_t(*f.output->y_index) * f.output->slice_elems);
                                out = nullptr;
                            }
                        }
                    }
                }
                if (out)
#pragma unroll
                    for (int k = 0; k < 8; ++k)
#pragma unroll
                        for (int e = 0; e < 2; ++e)
                            if (row_of_out(k, e) < kPhi) out[at_of(k, e)] = v[k][e];
                if (INVERSE && cw == 0) {  // coefficient 0 = sum(X) / 127 - T
                    int32_t s = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) s = cnorm(s + sums[done][k * 32 + lane], q);
                    out[base] = cnorm(smul(s, int32_t(lt.w127_inv[127 * 2]), q, q_inv) - a0, q);
                }
            }
            if (gathering) {
                if constexpr (INVERSE && FINISH == 2) {
                    const auto& f = fin[plane];
#pragma unroll
                    for (int k = 0; k < 8; ++k)
#pragma unroll
                        for (int e = 0; e < 2; ++e) u[k][e] = row_of(k, e) < kPhi ? f.constant : 0;
                    for (unsigned term = 0; term < f.terms; ++term)
#pragma unroll
                        for (int k = 0; k < 8; ++k)
#pragma unroll
                            for (int e = 0; e < 2; ++e)
                                if (row_of(k, e) < kPhi)
                                    u[k][e] = cnorm(u[k][e] + smul(__ldcs(f.sources[term] + base + unsigned(row_of(k, e)) * n),
                                                                   f.scalars[term], c.q, c.q_inv), c.q);
                } else
#pragma unroll
                for (int k0 = 0; k0 < 8; k0 += kBatch) {
                    if (k0)
#pragma unroll
                        for (int k = 0; k < kBatch; ++k)
#pragma unroll
                            for (int e = 0; e < 2; ++e) raw[k][e] = fetch(row_of(k0 + k, e));
#pragma unroll
                    for (int k = 0; k < kBatch; ++k)
#pragma unroll
                        for (int e = 0; e < 2; ++e) u[k0 + k][e] = row_of(k0 + k, e) < kPhi ? form(raw[k][e]) : 0;
                }
                if (!INVERSE && cw == 0) a0s[slot][lane] = form(raw0);
                int32_t sum = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int32_t lo = cnorm(u[k][0] + u[k][1], c.q), hi = cnorm(u[k][0] - u[k][1], c.q);
                    sum = cnorm(sum + lo, c.q);
                    const int at = lane * 64 + ((cw + 8 * k) ^ swizzle(lane));
                    W[i & 1][0][at] = pack(lo);
                    W[i & 1][1][at] = pack(hi);
                }
                if constexpr (INVERSE) sums[slot][cw * 32 + lane] = sum;
            }
        }
        if (warp < 8 && i >= 1 && i <= steps) {
            const int t = blockIdx.x + (i - 1) * gridDim.x;
            const GLSModConst& smod = limbs[batch[plane_of(t)].limb].smod;
            const int32_t q = smod.q;
            const uint32_t q_inv = smod.q_inv;
            const int h = warp & 1, m0 = (warp >> 1) * 16 + g;
            auto& hv = halves[(i - 1) & 1][h];
            const uint32_t* const Wh = W[(i - 1) & 1][h];
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                int acc[2][4][4] = {};
                const uint2* A = tables[(i - 1) & 1] + h * 4 * 128 + (m0 - t4 + 63);
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    uint32_t b[2][2];
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int col = 16 * pass + 8 * nt + g, sw = swizzle(col) ^ t4;
                        b[nt][0] = Wh[col * 64 + ((kt * 8) ^ sw)], b[nt][1] = Wh[col * 64 + ((kt * 8 + 4) ^ sw)];
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint2 lo = A[j * 128 - 8 * kt], hi = A[j * 128 - 8 * kt - 4];
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt)
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                                "{%0,%1,%2,%3};"
                                : "+r"(acc[nt][j][0]), "+r"(acc[nt][j][1]), "+r"(acc[nt][j][2]), "+r"(acc[nt][j][3])
                                : "r"(lo.x), "r"(lo.y), "r"(hi.x), "r"(hi.y), "r"(b[nt][0]), "r"(b[nt][1]));
                    }
                }
                // Planes combine as (C0 + 256 C1) + 2^16 (C2 + 256 C3), each pair below 2^31.
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int e2 = 0; e2 < 2; ++e2) {
                        int32_t v[2];
#pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            const int e = 2 * e2 + b;
                            const int64_t sum = int64_t(acc[nt][0][e] + 256 * acc[nt][1][e]) +
                                                int64_t(acc[nt][2][e] + 256 * acc[nt][3][e]) * 65536;
                            v[b] = cnorm(smred(sum, q, q_inv), q);
                        }
                        *reinterpret_cast<int2*>(&hv[m0 + 8 * e2][16 * pass + 8 * nt + 2 * t4]) = make_int2(v[0], v[1]);
                    }
            }
        }
        if (warp >= 8) __pipeline_wait_prior(0);
        __syncthreads();
    }
}

__global__ void w127_pair_kernel(__grid_constant__ const GLArray<GLPlaneRef, kMaxPlanes> batch,
    __grid_constant__ const GLArray<GLModDownEpilogue, kMaxPlanes> fin,
    const GLLimbTables* __restrict__ limbs, size_t elems) {
    GL_GRID_DEPENDENCY_WAIT();
    const GLPlaneRef re = batch[2 * blockIdx.y], im = batch[2 * blockIdx.y + 1];
    const GLLimbTables& lt = limbs[re.limb];
    const int32_t q = lt.smod.q;
    const uint32_t q_inv = lt.smod.q_inv;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elems; i += size_t(gridDim.x) * blockDim.x) {
        const int32_t a = re.ptr[i], b = smul(im.ptr[i], lt.i_root, q, q_inv);
        const int32_t u = cnorm(a + b, q), v = cnorm(a - b, q);
        const GLModDownEpilogue &f = fin[2 * blockIdx.y], &g = fin[2 * blockIdx.y + 1];
        f.out[i] = gl_moddown_finish(__ldcs(f.acc + i), u, f.out[i], f.m_mont, f.n_mont, q, q_inv);
        g.out[i] = gl_moddown_finish(__ldcs(g.acc + i), v, g.out[i], g.m_mont, g.n_mont, q, q_inv);
    }
}

template <bool INVERSE, int FINISH>
void run_w127(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
              const W127Desc<INVERSE, FINISH>* desc = nullptr, uint32_t rhs_y_mask = ~0u) {
    gl_device_require(tables.p() == 127 && tables.n() % kCols == 0 && y_extent * tables.n() * kPhi < (size_t{1} << 31),
                      "W127: needs p = 127, 32 | n and planes below 2^31 elements");
    constexpr size_t cap = kW127Capacity<INVERSE, FINISH>;
    const int tiles_per_plane = int(y_extent * tables.n() / kCols);
    gl_device_smem_optin(w127_kernel<INVERSE, FINISH>, kW127SharedBytes);
    for (size_t first = 0; first < launch.planes.size(); first += cap) {
        const int count = int(std::min(cap, launch.planes.size() - first));
        GLArray<GLPlaneRef, cap> batch{};
        GLArray<W127Desc<INVERSE, FINISH>, FINISH ? cap : 0> fin{};
        std::copy_n(launch.planes.begin() + first, count, batch.begin());
        if constexpr (FINISH != 0) std::copy_n(desc + first, count, fin.begin());
        const int tiles = count * tiles_per_plane, blocks = std::min(tiles, gl_device_sm_count());
        w127_kernel<INVERSE, FINISH><<<blocks, kThreads, kW127SharedBytes, launch.stream>>>(batch, fin,
            tables.device_limb_tables(), int(tables.n()), GLFastDiv(unsigned(FINISH == 6 ? count : tiles_per_plane)),
            tiles, rhs_y_mask);
        GL_CUDA_CHECK_LAST();
    }
}

}  // namespace

void gl_device_ntt_w127(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                        std::span<const GLModDownEpilogue> finish, bool no_acc) {
    if (launch.dir == GLNTTDirection::kInverse) run_w127<true, 0>(launch, tables, y_extent);
    else if (finish.empty()) run_w127<false, 0>(launch, tables, y_extent);
    else if (no_acc) run_w127<false, 2>(launch, tables, y_extent, finish.data());
    else run_w127<false, 5>(launch, tables, y_extent, finish.data());
}

void gl_device_ntt_w127(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                        std::span<const GLAffineRescalePlane> affine) {
    if (launch.dir == GLNTTDirection::kInverse) run_w127<true, 2>(launch, tables, y_extent, affine.data());
    else run_w127<false, 4>(launch, tables, y_extent, affine.data());
}

void gl_device_ntt_w127(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                        std::span<const GLWProductSource> products, uint32_t rhs_y_mask) {
    run_w127<true, 1>(launch, tables, y_extent, products.data(), rhs_y_mask);
}

void gl_device_ntt_w127_expand(std::span<const GLCtSFinishTarget> targets, const int64_t* quotient,
                               const GLNTTTables& tables) {
    GLNTTLaunch launch;
    for (const auto& t : targets)
        launch.planes.push_back({t.out, t.limb, t.part, reinterpret_cast<const int32_t*>(quotient)});
    run_w127<false, 6>(launch, tables, tables.n(), targets.data());
}

void gl_device_ntt_w127_pairs(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                              std::span<const GLModDownEpilogue> finishes) {
    run_w127<false, 0>(launch, tables, y_extent);
    const size_t elems = y_extent * tables.n() * tables.phi();
    size_t first = 0;
    gl_device_for_each_batch<GLPlaneRef, kMaxPlanes>(launch.planes, [&](const auto& batch, int count) {
        GLArray<GLModDownEpilogue, kMaxPlanes> fin{};
        std::copy_n(finishes.begin() + first, count, fin.begin());
        const dim3 grid(unsigned(std::min<size_t>((elems + 255) / 256, 2 * gl_device_sm_count())), unsigned(count / 2));
        w127_pair_kernel<<<grid, 256, 0, launch.stream>>>(batch, fin, tables.device_limb_tables(), elems);
        GL_CUDA_CHECK_LAST();
        first += count;
    });
}

}  // namespace cuda_gl
