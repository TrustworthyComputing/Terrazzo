#ifndef GL_CONTEXT_GL_KEY_SEED_HPP
#define GL_CONTEXT_GL_KEY_SEED_HPP

// A key's uniform a half expands from a 256-bit seed, each word depending only on (seed, family, element, tile, slot),
// so host and device regenerate the same words.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define GL_KEY_SEED_FN __host__ __device__ inline
#else
#define GL_KEY_SEED_FN inline
#endif

struct GLKeySeed {
    uint32_t w[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    bool active = false;
};

inline constexpr uint32_t kGlKeySeedFamilyGaloisDiagonal = 2u;

GL_KEY_SEED_FN uint32_t gl_key_seed_rotl(uint32_t x, int n) {
    return (x << n) | (x >> (32 - n));
}

#define GL_KEY_SEED_QR(a, b, c, d)                 \
    do {                                           \
        a += b; d ^= a; d = gl_key_seed_rotl(d, 16); \
        c += d; b ^= c; b = gl_key_seed_rotl(b, 12); \
        a += b; d ^= a; d = gl_key_seed_rotl(d, 8);  \
        c += d; b ^= c; b = gl_key_seed_rotl(b, 7);  \
    } while (0)

// RFC 8439 section 2.3 block function, full 20 rounds.
GL_KEY_SEED_FN void gl_chacha20_block(const uint32_t key[8],
                                      uint32_t counter,
                                      uint32_t n0,
                                      uint32_t n1,
                                      uint32_t n2,
                                      uint32_t out[16]) {
    uint32_t s0 = 0x61707865u, s1 = 0x3320646eu, s2 = 0x79622d32u, s3 = 0x6b206574u;
    uint32_t s4 = key[0], s5 = key[1], s6 = key[2], s7 = key[3];
    uint32_t s8 = key[4], s9 = key[5], s10 = key[6], s11 = key[7];
    uint32_t s12 = counter, s13 = n0, s14 = n1, s15 = n2;

    uint32_t x0 = s0, x1 = s1, x2 = s2, x3 = s3;
    uint32_t x4 = s4, x5 = s5, x6 = s6, x7 = s7;
    uint32_t x8 = s8, x9 = s9, x10 = s10, x11 = s11;
    uint32_t x12 = s12, x13 = s13, x14 = s14, x15 = s15;

#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = 0; i < 10; ++i) {
        GL_KEY_SEED_QR(x0, x4, x8, x12);
        GL_KEY_SEED_QR(x1, x5, x9, x13);
        GL_KEY_SEED_QR(x2, x6, x10, x14);
        GL_KEY_SEED_QR(x3, x7, x11, x15);
        GL_KEY_SEED_QR(x0, x5, x10, x15);
        GL_KEY_SEED_QR(x1, x6, x11, x12);
        GL_KEY_SEED_QR(x2, x7, x8, x13);
        GL_KEY_SEED_QR(x3, x4, x9, x14);
    }

    out[0] = x0 + s0;    out[1] = x1 + s1;    out[2] = x2 + s2;    out[3] = x3 + s3;
    out[4] = x4 + s4;    out[5] = x5 + s5;    out[6] = x6 + s6;    out[7] = x7 + s7;
    out[8] = x8 + s8;    out[9] = x9 + s9;    out[10] = x10 + s10; out[11] = x11 + s11;
    out[12] = x12 + s12; out[13] = x13 + s13; out[14] = x14 + s14; out[15] = x15 + s15;
}

GL_KEY_SEED_FN uint32_t gl_key_seed_elem(uint32_t digit,
                                         uint32_t key_index,
                                         uint32_t comp,
                                         uint32_t part) {
    return (((digit << 12) | (key_index & 0xFFFu)) << 2) | ((comp & 1u) << 1) |
           (part & 1u);
}

// x mod q from mu = floor(2^32 / q): the quotient estimate is short by at most one.
GL_KEY_SEED_FN uint32_t gl_key_seed_reduce(uint32_t x, uint32_t q, uint32_t mu) {
    const uint32_t r = x - static_cast<uint32_t>((static_cast<uint64_t>(x) * mu) >> 32) * q;
    return r >= q ? r - q : r;
}

// The only definition of the rejection rule, identical on host and device.
template <class Store>
GL_KEY_SEED_FN uint32_t gl_key_seed_round(const uint32_t key[8], uint32_t family, uint32_t elem, uint32_t tile,
                                          uint32_t round, uint32_t q, uint32_t mu, uint32_t need, Store store) {
    const uint64_t limit = static_cast<uint64_t>(mu) * q;
    uint32_t blk[16];
    gl_chacha20_block(key, round, tile, elem, family, blk);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int s = 0; s < 16; ++s) {
        if (((need >> s) & 1u) != 0u && blk[s] < limit) {
            store(s, gl_key_seed_reduce(blk[s], q, mu));
            need &= ~(1u << s);
        }
    }
    return need;
}

GL_KEY_SEED_FN void gl_key_seed_expand_tile(const uint32_t key[8],
                                            uint32_t family,
                                            uint32_t elem,
                                            uint32_t tile,
                                            uint32_t q,
                                            uint32_t out[16],
                                            uint32_t mu) {
    for (uint32_t need = 0xFFFFu, round = 0u; need != 0u; ++round)
        need = gl_key_seed_round(key, family, elem, tile, round, q, mu, need,
                                 [&](int s, uint32_t value) { out[s] = value; });
}

GL_KEY_SEED_FN int32_t gl_key_seed_center(uint32_t m, int32_t q) {
    const int32_t v = static_cast<int32_t>(m);
    return (m > (static_cast<uint32_t>(q) >> 1)) ? (v - q) : v;
}

GLKeySeed gl_draw_key_seed();

#endif  // GL_CONTEXT_GL_KEY_SEED_HPP
