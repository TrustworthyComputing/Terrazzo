#ifndef CUDA_GL_NTT_Y_TILE_CUH
#define CUDA_GL_NTT_Y_TILE_CUH

#include <cstdint>

#include "math/ntt/gl_ntt_device_tables.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {

constexpr int kGlYWarpsPerBlock = 8;
constexpr int kGlYThreadsPerBlock = kGlYWarpsPerBlock * 32;
constexpr unsigned kGlYFullMask = 0xffffffffu;

template <int N, bool INVERSE, int THREADS>
__device__ __forceinline__ void gl_y_stage_twiddles(int32_t* s_tab,
                                                    const GLXTables& xt,
                                                    int tid) {
    static_assert(N % 32 == 0, "Y lines are whole warps");
    const int32_t* __restrict__ t0 = INVERSE ? xt.inv : xt.fwd;
    for (int i = tid; i < N; i += THREADS) {
        s_tab[i] = t0[i];
    }
    if (INVERSE) {
        const int32_t* __restrict__ t1 = xt.inv_scaled;
        for (int i = tid; i < N; i += THREADS) {
            s_tab[N + i] = t1[i];
        }
    }
}

template <int N, bool INVERSE>
__device__ __forceinline__ void gl_y_butterfly(int32_t (&v)[N / 32],
                                               const int32_t* s_tab,
                                               const GLXTables& xt,
                                               const GLSModConst& c,
                                               int lane) {
    constexpr int R = N / 32;
    constexpr int LOGN = __builtin_ctz(N);
    if (!INVERSE) {
#pragma unroll
        for (int s = 0; s < LOGN; ++s) {
            const int m = 1 << s;
            const int k = N >> (s + 1);
            const int shift = LOGN - s;
            if (k >= 32) {
                const int d = k >> 5;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if ((r & d) == 0) {
                        const int32_t tw = s_tab[m + (r >> (shift - 5))];
                        gl_ntt_ct_butterfly(v[r], v[r + d], tw,
                                            c.q, c.q_inv);
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int pos = lane + 32 * r;
                    const int32_t p = __shfl_xor_sync(kGlYFullMask, v[r], k);
                    const int32_t tw = s_tab[m + (pos >> shift)];
                    // Lazy in [-q, q): the lower lane keeps a + w b, the upper a - w b.
                    const bool lower = (pos & k) == 0;
                    const int32_t t = gl_ntt_ct_mul(lower ? p : v[r], tw, c.q, c.q_inv);
                    const int32_t a = lower ? v[r] : p;
                    const int32_t u = a + (a < 0 ? c.q : 0);
                    const int32_t w = t + (t < 0 ? c.q : 0);
                    v[r] = lower ? (u - c.q) + w : u - w;
                }
            }
        }
    } else {
#pragma unroll
        for (int s = 0; s < LOGN - 1; ++s) {
            const int k = 1 << s;
            const int m = N >> (s + 1);
            const int shift = s + 1;
            if (k >= 32) {
                const int d = k >> 5;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if ((r & d) == 0) {
                        const int pos = lane + 32 * r;
                        const int i = pos >> shift;
                        gl_ntt_gs_butterfly(v[r], v[r + d],
                                            ((pos & (k - 1)) == 0) ? s_tab[N + m + i] : s_tab[m + i],
                                            c.q, c.q_inv);
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int pos = lane + 32 * r;
                    const int32_t p = __shfl_xor_sync(kGlYFullMask, v[r], k);
                    const int i = pos >> shift;
                    const int32_t psi =
                        ((pos & (k - 1)) == 0) ? s_tab[N + m + i] : s_tab[m + i];
                    const bool lower = (pos & k) == 0;
                    const int32_t a = v[r] + (v[r] < 0 ? c.q : 0);
                    const int32_t b = p + (p < 0 ? c.q : 0);
                    v[r] = lower ? (a - c.q) + b : gl_ntt_ct_mul(b - a, psi, c.q, c.q_inv);
                }
            }
        }
        {
            constexpr int d = (N / 2) >> 5;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if ((r & d) == 0) {
                    const int pos = lane + 32 * r;
                    const int32_t a0 = v[r] + (v[r] < 0 ? c.q : 0);
                    const int32_t a1 = v[r + d] + (v[r + d] < 0 ? c.q : 0);
                    const int32_t sum = (a0 - c.q) + a1;
                    const bool zero_pair = (pos == 0);
                    v[r] = zero_pair ? smul(sum, xt.n_inv, c.q, c.q_inv) : cnorm(sum, c.q);
                    v[r + d] = smul(a0 - a1, zero_pair ? xt.final_psi_n_inv : xt.final_psi, c.q, c.q_inv);
                }
            }
        }
    }
}

}

#endif
