#ifndef GL_ENCODING_HPP
#define GL_ENCODING_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "gl/ciphertext/gl_ciphertext.hpp"
#include "gl/context/gl_context.hpp"
#include "util/throw_if.hpp"

// The clear half of encoding: coefficients after the inverse FFTs, before rounding, so the FP64 transforms run once for
// any limb count.
MyVector<Complex> gl_encode_clear_coefficients(const GLHostContext& context, const MyVector<Matrix>& input,
                                               GLMessageEncodingState state = GLMessageEncodingState::xyw());
// N input^H at the slots of each W slot: one shared matrix (yx_only) or one per slot (xyw).
MyVector<Complex> gl_encode_matmul_clear_coefficients(const GLHostContext& context, std::span<const Matrix> input);
// The matmul-ready EvalW plaintext of a W-constant matrix over the given limbs: one stored W slot per limb.
GLEncoding gl_encode_wconst_x_matmul_evalw_custom_basis(const GLHostContext& context, const Matrix& slot_matrix,
                                                        std::span<const GLSplitModulusInfo> splits, long double scale);

// RLWE b = m + e - a s in EvalXW as {b, a}: Q limbs [0, units), then with sprout_bits > 0 the sprout's shadows.
std::array<MyVector<GLPoly3D>, 2> gl_encrypt(const GLHostContext& context, const MyVector<Matrix>& input,
                                             GLMessageEncodingState state, long double scale, size_t units,
                                             size_t sprout_bits, uint64_t seed);
// With sprout_bits > 0 the trailing shadows fold into the sprout, which joins the CRT.
MyVector<Matrix> gl_decrypt(const GLHostContext& context, const MyVector<MyVector<GLPoly3D>>& polys, size_t units,
                            size_t shadows, long double scale, GLDomain domain, GLMessageEncodingState state,
                            size_t sprout_bits);
MyVector<Complex> gl_decrypt_slice(const GLHostContext& context, const GLHostSliceCiphertext& slice);

// Over n X rows, ny Y columns and nw W slots: encode inverts X, Y, then W; decode applies W, Y, then X forward.
void gl_clear_inverse(const GLHostContext& context, MyVector<Complex>& v, size_t ny, size_t nw,
                      GLMessageEncodingState state);
void gl_clear_forward(const GLHostContext& context, MyVector<Complex>& v, size_t ny, size_t nw,
                      GLMessageEncodingState state);

template <class Apply>
inline Matrix gl_linear_map_matrix(size_t size, Apply apply) {
    Matrix matrix(size, MyVector<Complex>(size, Complex(0.0, 0.0)));
    for (size_t input = 0; input < size; ++input) {
        MyVector<Complex> line(size, Complex(0.0, 0.0));
        line[input] = Complex(1.0, 0.0);
        apply(line);
        for (size_t output = 0; output < size; ++output) matrix[output][input] = line[output];
    }
    return matrix;
}

Matrix gl_x_dft_matrix(const GLHostContext& context, bool forward, double scale);

void os_random_fill(void* out, size_t n);

// Seeded from 512 bits of OS entropy (a 32- or 64-bit seed caps everything derived below 128 bits). Not a CSPRNG: it
// only makes public uniform polynomials.
std::mt19937_64 gl_seeded_mt19937_64();

// Support |x| <= ceil(kGlGaussianTail sigma), sqrt(-2 ln(5e-32)): the cut tail's mass is near 2^-100.
inline constexpr double kGlGaussianTail = 12.00610553538285;

// Centered discrete Gaussian errors by inversion, one uniform draw per sample; each worker thread keeps its own
// sampler.
std::pair<MyVector<int64_t>, MyVector<int64_t>> gl_sample_split_noise(size_t coeff_count, double sigma);

// m += a s (m -= a s), m not aliasing a.
void gl_add_secret_product(GLPoly2D& m_u, GLPoly2D& m_v, const GLPoly2D& a_u, const GLPoly2D& a_v,
                           const GLSplitSecretKeyEval& s, const GLSplitModulusInfo& split, bool subtract = false);

// Grafting: R_{2^sprout_bits} has no NTT, so the sprout lives as shadow-prime residues; folding them gives the
// centered planes.

// Representatives in [-2^(sprout_bits-1), 2^(sprout_bits-1)).
inline int64_t gl_sprout_center(int64_t value, size_t sprout_bits) {
    if (sprout_bits == 0) return 0;
    const int shift = static_cast<int>(64 - sprout_bits);
    return static_cast<int64_t>(static_cast<uint64_t>(value) << shift) >> shift;
}

// Garner over the shadows: centered mixed-radix digits reconstruct in (-prod/2, prod/2]. Shadows below 2^30 keep each
// partial residue in 64 bits, and only the low bits survive, so the sum is exact mod 2^64.
template <class Residue, class Word>
void gl_fold_shadows(const MyVector<GLSplitModulusInfo>& splits, size_t bits, size_t count, Residue&& residue,
                     Word* re, Word* im) {
    const size_t m = splits.size();
    throw_if(m == 0 || m > 8, "gl_fold_shadows: one to eight shadows");
    uint64_t s[8], inv_prefix[8] = {}, prefix_mod[8][8];
    unsigned __int128 prefix[8], product = 1;
    for (size_t j = 0; j < m; ++j) {
        s[j] = splits[j].modulus, prefix[j] = product;
        if (j > 0) inv_prefix[j] = mod_inverse(static_cast<uint64_t>(product % s[j]), s[j]);
        product *= s[j];
    }
    for (size_t j = 0; j < m; ++j)
        for (size_t i = 0; i < m; ++i) prefix_mod[j][i] = static_cast<uint64_t>(prefix[i] % s[j]);
    const auto fold = [&](const uint64_t* x) {
        int64_t digits[8];
        digits[0] = center_mod_q(x[0], s[0]);
        uint64_t v = static_cast<uint64_t>(digits[0]);
        for (size_t j = 1; j < m; ++j) {
            int64_t partial = 0;
            for (size_t i = 0; i < j; ++i) partial += digits[i] * static_cast<int64_t>(prefix_mod[j][i]);
            const int64_t sj = static_cast<int64_t>(s[j]), r = partial % sj;
            const uint64_t diff = sub_mod_q(x[j] % s[j], static_cast<uint64_t>(r < 0 ? r + sj : r), s[j]);
            digits[j] = center_mod_q(diff * inv_prefix[j] % s[j], s[j]);
            v += static_cast<uint64_t>(digits[j]) * static_cast<uint64_t>(prefix[j]);
        }
        return static_cast<Word>(gl_sprout_center(static_cast<int64_t>(v), bits));
    };
    for (size_t idx = 0; idx < count; ++idx) {
        uint64_t xs[2][8];
        for (size_t j = 0; j < m; ++j) std::tie(xs[0][j], xs[1][j]) = residue(j, idx);
        re[idx] = fold(xs[0]), im[idx] = fold(xs[1]);
    }
}

// An explicit nonzero seed keeps the deterministic replay contract.
inline GLKeySeed gl_sprout_seed(uint64_t deterministic_seed = 0) {
    if (deterministic_seed == 0) return gl_draw_key_seed();
    GLKeySeed seed;
    std::mt19937_64 gen(deterministic_seed);
    for (uint32_t& word : seed.w) word = static_cast<uint32_t>(gen());
    seed.active = true;
    return seed;
}

// Eight (re, im) pairs per ChaCha20 block, independent of the thread count.
inline void gl_sample_packed_uniform(const GLKeySeed& seed, size_t sprout_bits, int32_t* re, int32_t* im, size_t count) {
    throw_if(!seed.active || sprout_bits == 0 || sprout_bits > kGlMaxSproutBits,
             "gl_sample_packed_uniform: need an active seed and supported sprout width");
    const size_t blocks = count / 8 + (count % 8 != 0);
#pragma omp parallel for schedule(static) if (blocks > 1)
    for (size_t block = 0; block < blocks; ++block) {
        uint32_t words[16];
        gl_chacha20_block(seed.w, static_cast<uint32_t>(block), static_cast<uint32_t>(block >> 32), 0, 0, words);
        const size_t end = std::min(count - block * 8, size_t{8});
        for (size_t i = 0; i < end; ++i) {
            re[block * 8 + i] = static_cast<int32_t>(gl_sprout_center(words[2 * i], sprout_bits));
            im[block * 8 + i] = static_cast<int32_t>(gl_sprout_center(words[2 * i + 1], sprout_bits));
        }
    }
}

#endif  // GL_ENCODING_HPP
