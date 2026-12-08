#ifndef CUDA_GL_NTT_SMOD_CUH
#define CUDA_GL_NTT_SMOD_CUH

#include <cstdint>

#if defined(__CUDACC__)
#  define GL_SMOD_HD __host__ __device__ __forceinline__
#else
#  define GL_SMOD_HD inline
#endif

namespace cuda_gl {

struct GLSModConst {
    int32_t  q;
    uint32_t q_inv;
    int32_t  r2;
    int32_t  one_mont;
    uint64_t mu;
};

GL_SMOD_HD int64_t mul_wide_s32(int32_t a, int32_t b) {
#if defined(__CUDA_ARCH__)
    int64_t r;
    asm("mul.wide.s32 %0, %1, %2;" : "=l"(r) : "r"(a), "r"(b));
    return r;
#else
    return static_cast<int64_t>(a) * static_cast<int64_t>(b);
#endif
}

GL_SMOD_HD int32_t smred(int64_t T, int32_t q, uint32_t q_inv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // T - m q in one wide multiply-add (its low word is zero); sm_80 does better with the split form.
    const int32_t m = static_cast<int32_t>(static_cast<uint32_t>(T) * q_inv);
    int64_t r;
    asm("mad.wide.s32 %0, %1, %2, %3;" : "=l"(r) : "r"(m), "r"(-q), "l"(T));
    return static_cast<int32_t>(r >> 32);
#elif defined(__CUDA_ARCH__)
    int32_t lo, hi;
    asm("mov.b64 {%0, %1}, %2;" : "=r"(lo), "=r"(hi) : "l"(T));
    const int32_t m = static_cast<int32_t>(static_cast<uint32_t>(lo) * q_inv);
    return hi - __mulhi(m, q);
#else
    const int32_t m = static_cast<int32_t>(static_cast<uint32_t>(T) * q_inv);
    const int64_t t = T - static_cast<int64_t>(m) * static_cast<int64_t>(q);
    return static_cast<int32_t>(t >> 32);
#endif
}

GL_SMOD_HD int32_t cnorm(int32_t x, int32_t q) {
    const int32_t h = q >> 1;
#if defined(__CUDA_ARCH__)
    int32_t r = x;
    asm("{\n\t.reg .pred p, n;\n\tsetp.gt.s32 p, %1, %2;\n\tsetp.lt.s32 n, %1, %3;\n\t"
        "@p sub.s32 %0, %1, %4;\n\t@n add.s32 %0, %1, %4;\n\t}" : "+r"(r) : "r"(x), "r"(h), "r"(-h), "r"(q));
    return r;
#else
    return x - (((x > h) - (x < -h)) * q);
#endif
}

GL_SMOD_HD int32_t smul(int32_t a, int32_t b, int32_t q, uint32_t q_inv) {
    const int32_t value = smred(mul_wide_s32(a, b), q, q_inv);
    return cnorm(value, q);
}

GL_SMOD_HD int32_t smul(int32_t a, int32_t b, const GLSModConst& c) {
    return smul(a, b, c.q, c.q_inv);
}

GL_SMOD_HD int32_t sadd_mod(int32_t a, int32_t b, int32_t q) {
    const int64_t sum = static_cast<int64_t>(a) + static_cast<int64_t>(b);
    const int64_t h = static_cast<int64_t>(q >> 1);
    return static_cast<int32_t>(
        sum - (((sum > h) - (sum < -h)) * static_cast<int64_t>(q)));
}

// x mod q in [0, q) for x in [-q, q): unsigned x exceeds x + q exactly when x < 0.
GL_SMOD_HD int32_t gl_lift(int32_t x, int32_t q) {
    const uint32_t a = static_cast<uint32_t>(x), b = a + static_cast<uint32_t>(q);
    return static_cast<int32_t>(a < b ? a : b);
}

GL_SMOD_HD int32_t gl_moddown_finish(int32_t acc, int32_t value, int32_t old, int32_t m_mont, int32_t n_mont,
                                     int32_t q, uint32_t q_inv) {
    // Centered m and n keep m (acc - value) + n old below 0.75 q^2: one reduction.
    return cnorm(smred(mul_wide_s32(acc - value, m_mont) + mul_wide_s32(old, n_mont), q, q_inv), q);
}

GL_SMOD_HD int32_t gl_ntt_ct_mul(int32_t a,
                                 int32_t b,
                                 int32_t q,
                                 uint32_t q_inv) {
    return smred(mul_wide_s32(a, b), q, q_inv);
}

GL_SMOD_HD void gl_ntt_ct_butterfly(int32_t& a,
                                    int32_t& b,
                                    int32_t w,
                                    int32_t q,
                                    uint32_t q_inv) {
    // Canonical u/v keep both signed outputs in [-q, q); subtracting q before adding avoids overflow.
    const int32_t t = gl_ntt_ct_mul(b, w, q, q_inv);
    const int32_t u = gl_lift(a, q);
    const int32_t v = gl_lift(t, q);
    b = u - v;
    a = (u - q) + v;
}

// Gentleman-Sande on a, b in [-q, q): the sum stays in [-q, q), the lazy product in (-q, q).
GL_SMOD_HD void gl_ntt_gs_butterfly(int32_t& a,
                                    int32_t& b,
                                    int32_t w,
                                    int32_t q,
                                    uint32_t q_inv) {
    const int32_t u = gl_lift(a, q);
    const int32_t v = gl_lift(b, q);
    a = (u - q) + v;
    b = gl_ntt_ct_mul(u - v, w, q, q_inv);
}

GL_SMOD_HD int32_t to_mont(int32_t x, const GLSModConst& c) {
    return smul(x, c.r2, c.q, c.q_inv);
}

GL_SMOD_HD int32_t from_mont(int32_t x, const GLSModConst& c) {
    return smred(static_cast<int64_t>(x), c.q, c.q_inv);
}

}

#endif
