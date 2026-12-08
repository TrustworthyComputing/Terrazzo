#include "operations/arith/gl_device_sanitize_kernel.hpp"

#include "gl/context/gl_key_seed.hpp"
#include "runtime/cuda_check.cuh"

namespace cuda_gl {
namespace {

constexpr uint32_t kSanitizeFamily = 0x53414e49u;  // separates this stream from the key families
constexpr int kUrandWords = 8;

// Block counter k * 256 + b (b wraps after 4096 words with probability below 2^-4000).
struct Stream {
    const uint32_t* seed;
    uint32_t n0, n1, base, block = 0;
    int pos = 16;
    uint32_t w[16];
    __device__ uint32_t next() {
        if (pos == 16) gl_chacha20_block(seed, base + (block++ & 255u), n0, n1, kSanitizeFamily, w), pos = 0;
        return w[pos++];
    }
};

// A uniform deviate in (0, 1) sampled lazily 32 bits at a time (Karney's u-rand).
struct Urand {
    uint32_t w[kUrandWords];
    int n = 0;
    __device__ uint32_t word(int i, Stream& s) {
        while (n <= i) w[n++] = s.next();
        return w[i];
    }
};
__device__ bool less(Urand& x, Urand& y, Stream& s) {
    for (int i = 0; i < kUrandWords; ++i)
        if (const uint32_t a = x.word(i, s), b = y.word(i, s); a != b) return a < b;
    return false;
}
__device__ bool less(Urand& x, const uint32_t (&js)[6], Stream& s) {
    for (int i = 0; i < 6; ++i)
        if (const uint32_t a = x.word(i, s); a != js[5 - i]) return a < js[5 - i];
    return false;
}

// Karney, "Sampling Exactly from the Normal Distribution", Algorithm D, with mu = 0 and sigma = 2^L.
__device__ bool H(Stream& s) {  // true with probability exp(-1/2)
    Urand p, q;
    if (p.word(0, s) >> 31) return true;
    for (;;) {
        q = {};
        if (!less(q, p, s)) return false;
        p = {};
        if (!less(p, q, s)) return true;
    }
}
__device__ int C(uint32_t m, Stream& s) {  // -1, 0, 1 with probabilities 1/m, 1/m, 1 - 2/m
    const uint64_t limit = (uint64_t{1} << 32) - (0u - m) % m;
    uint32_t w;
    do w = s.next();
    while (w >= limit);
    return w % m == 0 ? -1 : w % m == 1 ? 0 : 1;
}
__device__ bool B(uint32_t k, const uint32_t (&js)[6], Stream& s) {  // true with probability exp(-x (2k + x) / (2k + 2))
    const uint32_t m = 2 * k + 2;
    Urand p, q;
    unsigned n = 0;
    for (bool first = true;; ++n, first = false) {
        int f = k ? 0 : C(m, s);
        if (f < 0) break;
        q = {};
        if (!(first ? less(q, js, s) : less(q, p, s))) break;
        if (k) f = C(m, s);
        if (f < 0) break;
        if (f == 0 && (p = {}, !less(p, js, s))) break;
        p = q;
    }
    return (n & 1u) == 0;
}
__device__ bool gaussian(Stream& s, uint32_t L, uint32_t (&M)[6]) {
    for (;;) {
        uint32_t k = 0;  // D1: k with probability exp(-k/2) (1 - exp(-1/2)); k >= 32 restarts
        while (H(s) && ++k < 32) {
        }
        if (k == 32) continue;
        uint32_t trials = k * (k - 1);  // D2
        while (trials && H(s)) --trials;
        if (trials) continue;
        const bool negative = s.next() >> 31;  // D3
        uint32_t js[6];  // D4
        bool zero = true;
        for (int i = 0; i < 6; ++i) {
            const int bits = static_cast<int>(L) - 32 * i;
            M[i] = bits <= 0 ? 0u : bits >= 32 ? s.next() : s.next() & ((1u << bits) - 1u);
            zero &= M[i] == 0;
        }
        const int shift = static_cast<int>(192 - L), ws = shift / 32, bs = shift % 32;
        for (int i = 0; i < 6; ++i)
            js[i] = (i >= ws ? M[i - ws] << bs : 0u) | (bs && i > ws ? M[i - ws - 1] >> (32 - bs) : 0u);
        if (k == 0 && zero && negative) continue;  // D6: 0 counted once
        uint32_t t = 0;  // D7
        while (t <= k && B(k, js, s)) ++t;
        if (t <= k) continue;
        uint64_t carry = static_cast<uint64_t>(k) << L % 32;  // D8: k sigma + j
        for (int i = static_cast<int>(L / 32); i < 6 && carry; ++i) {
            carry += M[i];
            M[i] = static_cast<uint32_t>(carry), carry >>= 32;
        }
        return negative;
    }
}

__device__ uint32_t mod_words(const uint32_t (&w)[6], uint32_t q) {
    uint64_t r = 0;
    for (int i = 5; i >= 0; --i) r = ((r << 32) | w[i]) % q;
    return static_cast<uint32_t>(r);
}

__device__ int cbd21(uint32_t lo, uint32_t hi) {
    const uint64_t x = lo | (static_cast<uint64_t>(hi) << 32);
    return __popcll(x & 0x1FFFFFull) - __popcll((x >> 21) & 0x1FFFFFull);
}

__device__ int sparse_ternary(uint32_t byte) { return (byte >> 2) != 0 ? 0 : (byte & 1u) ? 1 : -1; }

__device__ uint32_t signed_mod(int64_t x, uint32_t q) {
    const int64_t r = x % static_cast<int64_t>(q);
    return static_cast<uint32_t>(r < 0 ? r + q : r);
}

__device__ int32_t centered_mont(uint32_t residue, uint32_t q) {
    const uint32_t m = static_cast<uint32_t>((static_cast<uint64_t>(residue) << 32) % q);
    return m > q / 2 ? static_cast<int32_t>(m) - static_cast<int32_t>(q) : static_cast<int32_t>(m);
}

__global__ void sanitize_sample_kernel(const __grid_constant__ GLSanitizeArgs args, size_t coefficients) {
    GL_GRID_DEPENDENCY_WAIT();
    const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= coefficients) return;
    Stream s{args.seed, static_cast<uint32_t>(args.nonce), static_cast<uint32_t>(args.nonce >> 32),
             static_cast<uint32_t>(k) * 256u};
    const uint32_t vw = s.next();
    const int v[2] = {sparse_ternary(vw & 0xFFu), sparse_ternary((vw >> 8) & 0xFFu)};
    int e0[2], e1[2];
    for (int part = 0; part < 2; ++part) {
        const uint32_t a = s.next(), b = s.next();
        e0[part] = cbd21(a, b);
    }
    for (int part = 0; part < 2; ++part) {
        const uint32_t a = s.next(), b = s.next();
        e1[part] = cbd21(a, b);
    }
    uint32_t g[2][6];
    bool negative[2];
    for (int part = 0; part < 2; ++part) negative[part] = gaussian(s, args.log_sigma, g[part]);
    for (uint32_t l = 0; l < args.limbs; ++l) {
        const GLSanitizeLimb& limb = args.limb[l];
        const uint32_t q = limb.q;
        uint32_t values[3][2];
        for (int part = 0; part < 2; ++part) {
            const uint32_t r = mod_words(g[part], q), gq = negative[part] ? (q - r) % q : r;
            values[0][part] = signed_mod(v[part], q);
            values[1][part] = (gq + signed_mod(e0[part], q)) % q;
            values[2][part] = signed_mod(e1[part], q);
        }
        for (int c = 0; c < 3; ++c) {
            const uint64_t rooted = static_cast<uint64_t>(limb.i_root) * values[c][1] % q;
            const uint32_t u = static_cast<uint32_t>((values[c][0] + rooted) % q);
            const uint32_t sm = static_cast<uint32_t>((values[c][0] + q - rooted) % q);
            limb.planes[c][0][k] = centered_mont(u, q);
            limb.planes[c][1][k] = centered_mont(sm, q);
        }
    }
}

}  // namespace

void gl_device_launch_sanitize_sample(const GLSanitizeArgs& args, size_t coefficients) {
    constexpr unsigned kThreads = 128;
    sanitize_sample_kernel<<<static_cast<unsigned>((coefficients + kThreads - 1) / kThreads), kThreads>>>(
        args, coefficients);
    GL_CUDA_CHECK_LAST();
}

}  // namespace cuda_gl
