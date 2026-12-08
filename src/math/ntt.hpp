#ifndef NTT_HPP
#define NTT_HPP

#include <cstddef>
#include <cstdint>

#include "gl/ciphertext/gl_ciphertext.hpp"

// Forward maps natural to bit-reversed order; values stay in [0, 2q).
struct GLCyclicNTT {
    uint32_t q = 0;
    size_t n = 0;
    MyVector<uint32_t> forward, forward_shoup, inverse, inverse_shoup;
    uint32_t n_inv = 0, n_inv_shoup = 0;
    uint32_t last_inverse = 0, last_inverse_shoup = 0;
};

// The W transform over a prime p: Rader's cyclic convolution of phi = p - 1 points.
struct GLRaderNTT {
    size_t phi = 0;
    MyVector<size_t> generator_powers, inverse_generator_powers;
    uint64_t zeta = 0;  // the primitive p-th root the evaluations are at
    GLCyclicNTT convolution;
    uint32_t inv_p = 0, inv_p_shoup = 0;
    // Entry 0 replaces the zero-frequency product: -1/N forward, -inv_p/N inverse.
    MyVector<uint32_t> forward_kernel, forward_kernel_shoup, inverse_kernel, inverse_kernel_shoup;
};

struct GLNTTPlan {
    uint64_t q;
    size_t n;
    uint64_t x_omega = 0;
    uint64_t x_plus_twist_root = 0;
    uint64_t x_minus_twist_root = 0;
    GLCyclicNTT x_plus;
    GLCyclicNTT x_minus;
    GLRaderNTT w_rader;
};

GLSplitModulusInfo gl_make_split_modulus_info(uint64_t q);
GLNTTPlan gl_make_ntt_plan(size_t n, size_t p, const GLSplitModulusInfo& split);

// Destination exponent e reads source exponent index e + offset, x_omega^offset = dst_twist^index / src_twist.
MyVector<size_t> gl_x_eval_dst_to_src_map(const GLNTTPlan& plan, uint64_t index, uint64_t dst_twist,
                                          uint64_t src_twist, const MyVector<size_t>& bit_reverse);

void gl_transform_slice_domain_inplace(const GLNTTPlan& plan, GLPoly2D& u, GLPoly2D& v, GLDomain source_domain,
                                       GLDomain target_domain);
void gl_eval_x_pair_inplace(const GLNTTPlan& plan, GLPoly2D& u, GLPoly2D& v, bool forward);
// Parallel across (polynomial, slice) instead of a nested team per limb, so few limbs still occupy every core.
void gl_transform_poly3d_batch_domain_inplace(const MyVector<const GLNTTPlan*>& plans, const MyVector<GLPoly3D*>& polys,
                                              GLDomain source_domain, GLDomain target_domain);

#endif  // NTT_HPP
