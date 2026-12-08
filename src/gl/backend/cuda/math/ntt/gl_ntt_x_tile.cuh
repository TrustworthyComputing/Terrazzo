#ifndef CUDA_GL_NTT_X_TILE_CUH
#define CUDA_GL_NTT_X_TILE_CUH

#include <cstdint>
#include <utility>

#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {

// A thread's twiddles of one stage are contiguous: one vector load fetches up to four.
template <int C>
__device__ __forceinline__ void gl_x_twiddle_run(int32_t (&w)[C], const int32_t* __restrict__ p) {
    if constexpr (C == 1) {
        w[0] = __ldg(p);
    } else if constexpr (C == 2) {
        const int2 v = __ldg(reinterpret_cast<const int2*>(p));
        w[0] = v.x;
        w[1] = v.y;
    } else {
#pragma unroll
        for (int i = 0; i < C; i += 4) {
            const int4 v = __ldg(reinterpret_cast<const int4*>(p + i));
            w[i] = v.x;
            w[i + 1] = v.y;
            w[i + 2] = v.z;
            w[i + 3] = v.w;
        }
    }
}

template <int N, int G, int E>
__device__ __forceinline__ void gl_x_fwd_stages_high(int32_t (&v)[E],
                                                     const int32_t* __restrict__ tw,
                                                     int32_t q,
                                                     uint32_t q_inv) {
    [&]<int... S>(std::integer_sequence<int, S...>) {
        ([&] {
            constexpr int k = N >> (S + 1), m = 1 << S, kk = k / G;
            int32_t w[m];
            gl_x_twiddle_run(w, tw + m);
#pragma unroll
            for (int t = 0; t < E; ++t)
                if ((t & kk) == 0) gl_ntt_ct_butterfly(v[t], v[t + kk], w[G * t / (2 * k)], q, q_inv);
        }(), ...);
    }(std::make_integer_sequence<int, __builtin_ctz(N) - __builtin_ctz(G)>{});
}

template <int N, int G, int E>
__device__ __forceinline__ void gl_x_fwd_stages_low(int32_t (&v)[E],
                                                    const int32_t* __restrict__ tw,
                                                    int grp,
                                                    int32_t q,
                                                    uint32_t q_inv) {
    [&]<int... S>(std::integer_sequence<int, S...>) {
        ([&] {
            constexpr int k = G >> (S + 1), m = N / (2 * k), C = E / (2 * k);
            int32_t w[C];
            gl_x_twiddle_run(w, tw + m + grp * C);
#pragma unroll
            for (int e = 0; e < E; ++e)
                if ((e & k) == 0) gl_ntt_ct_butterfly(v[e], v[e + k], w[e / (2 * k)], q, q_inv);
        }(), ...);
    }(std::make_integer_sequence<int, __builtin_ctz(G)>{});
}

// Values stay lazy in [-q, q) until the last high stage centers them.
template <int N, int G, int E>
__device__ __forceinline__ void gl_x_inv_stages_low(int32_t (&v)[E],
                                                    const int32_t* __restrict__ ti,
                                                    const int32_t* __restrict__ tis,
                                                    int grp,
                                                    int32_t q,
                                                    uint32_t q_inv) {
    [&]<int... S>(std::integer_sequence<int, S...>) {
        ([&] {
            constexpr int k = 1 << S, m = N / (2 * k), C = E / (2 * k);
            int32_t ws[C], wi[C];
            gl_x_twiddle_run(ws, tis + m + grp * C);
            if constexpr (k > 1) gl_x_twiddle_run(wi, ti + m + grp * C);
#pragma unroll
            for (int e = 0; e < E; ++e) {
                if ((e & k) == 0)
                    gl_ntt_gs_butterfly(v[e], v[e + k], (e & (k - 1)) == 0 ? ws[e / (2 * k)] : wi[e / (2 * k)],
                                        q, q_inv);
            }
        }(), ...);
    }(std::make_integer_sequence<int, __builtin_ctz(G)>{});
}

template <int N, int G, int E>
__device__ __forceinline__ void gl_x_inv_stages_high(int32_t (&v)[E],
                                                     const GLXTables& xt,
                                                     int grp,
                                                     int32_t q,
                                                     uint32_t q_inv) {
    [&]<int... S>(std::integer_sequence<int, S...>) {
        ([&] {
            constexpr int k = G << S, m = N / (2 * k), kk = k / G;
            int32_t ws[m], wi[m];
            if constexpr (k != N / 2) {
                gl_x_twiddle_run(ws, xt.inv_scaled + m);
                gl_x_twiddle_run(wi, xt.inv + m);
            }
#pragma unroll
            for (int t = 0; t < E; ++t) {
                if ((t & kk) == 0) {
                    const bool jzero = ((grp + G * t) & (k - 1)) == 0;
                    if constexpr (k == N / 2) {
                        const int32_t a = gl_lift(v[t], q);
                        const int32_t b = gl_lift(v[t + kk], q);
                        const int32_t sum = (a - q) + b;
                        v[t] = jzero ? smul(sum, xt.n_inv, q, q_inv) : cnorm(sum, q);
                        v[t + kk] = smul(a - b, jzero ? xt.final_psi_n_inv : xt.final_psi, q, q_inv);
                    } else {
                        gl_ntt_gs_butterfly(v[t], v[t + kk], jzero ? ws[G * t / (2 * k)] : wi[G * t / (2 * k)], q,
                                            q_inv);
                    }
                }
            }
        }(), ...);
    }(std::make_integer_sequence<int, __builtin_ctz(N) - __builtin_ctz(G)>{});
}

}

#endif
