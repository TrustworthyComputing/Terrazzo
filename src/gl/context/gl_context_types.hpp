#ifndef GL_CONTEXT_TYPES_HPP
#define GL_CONTEXT_TYPES_HPP

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include "gl/ciphertext/gl_ciphertext.hpp"
#include "gl/context/gl_key_seed.hpp"
#include "util/aligned_vector.hpp"

// Packed (re, im) planes centered mod 2^top_sprout_bits; top_sprout_bits <= 30 keeps them in int32_t.
struct GLSproutKeyPart {
    MyVector<int32_t> a_re;
    MyVector<int32_t> a_im;
    MyVector<int32_t> b_re;
    MyVector<int32_t> b_im;
};

// Canonical [0, q) residues, converted at upload.
struct GLSplitPoly2D {
    GLPoly2D u, v;

    GLSplitPoly2D(size_t n, size_t phi_p) : u(n, phi_p), v(n, phi_p) {}
    size_t n() const { return u.n; }
    size_t phi_p() const { return u.phi_p; }
    size_t size() const { return u.size(); }
};

struct GLHostSliceCiphertext {
    MyVector<MyVector<GLSplitPoly2D>> polys;
    MyVector<uint64_t> moduli;
    long double scale = 1.0L;
    GLDomain domain = GLDomain::Coeff;
    GLMessageEncodingState message_encoding_state = GLMessageEncodingState::coeff();
    size_t q_limb_count = 0;
    size_t shadow_limb_count = 0;
    uint8_t sprout_bits = 0;
    GLExactScale exact_scale{};
};

template <class Poly>
struct GLHybridSwitchKeyPartOf {
    MyVector<Poly> a_qp;
    MyVector<Poly> b_qp;
    // A seeded a half: a_qp holds placeholders, the GPU uploads b_qp and regenerates a.
    GLKeySeed a_seed;
};

using GLHybridSwitchKeyPart = GLHybridSwitchKeyPartOf<GLSplitPoly2D>;
using GLHybridSwitchKeyPart3D = GLHybridSwitchKeyPartOf<GLPoly3D>;

#endif  // GL_CONTEXT_TYPES_HPP
