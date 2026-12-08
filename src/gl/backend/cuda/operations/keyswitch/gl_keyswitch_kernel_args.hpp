#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <cuda_runtime_api.h>
#include <cuda_runtime.h>

#include "gl/parameters/gl_sprout_capacity.hpp"
#include "math/crt/gl_shadow_crt_consts.hpp"
#include <utility>

#include "math/ntt/gl_ntt_device_tables.hpp"
#include "math/ntt/gl_ntt_plane_args.hpp"
#include "runtime/gl_device_array.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {

inline constexpr uint32_t kSigmaIndexMask = (1u << 30) - 1u;
inline constexpr uint32_t kSigmaPartBit = 1u << 30;
// Bounded by the W BSGS baby summing DIGITS + 1 centered products in int64.
inline constexpr size_t kGlKsMaxDigits = 6;
template <class F>
void gl_with_digit_count(size_t digits, F&& f) {
    [&]<size_t... I>(std::index_sequence<I...>) {
        (void)((digits == I + 1 ? (f.template operator()<static_cast<int>(I + 1)>(), true) : false) || ...);
    }(std::make_index_sequence<kGlKsMaxDigits>{});
}

struct GLKeySeedArgs {
    uint32_t seed[8];
};
inline constexpr size_t kGlKsMaxQp = 68;  // active Q limbs + P limbs (+ sprouts)
inline constexpr size_t kGlKsMaxSrc = 32;  // alpha (per-digit source limbs)
inline constexpr size_t kGlWBsgsMaxNonzeroGiants = 15;
inline constexpr size_t kGlMaxDrops = 2;  // Q limbs one rational rescale drops

// Per source q: q^-1 mod 2^32, qhat^-1 / 2, qhat^-1 / 2i; per target p: p^-1 mod 2^32, 1 / p and the Montgomery output
// factors.
struct alignas(16) GLBConvSrc {
    int32_t q;
    uint32_t q_inv;
    int32_t inv_two;
    int32_t inv_two_i;
};
struct alignas(16) GLBConvDst {
    int32_t p;
    uint32_t p_inv;
    float p_rcp;
    int32_t f;
    int32_t f_i;
};

struct GLModUpPlan {
    const GLModUpDst* dst = nullptr;  // [k_out]
    const int32_t* qhat_r = nullptr;  // [k_out][alpha], centered
    int alpha = 0;
    int k_out = 0;
    // Certified rows c qhat_r R (c the least multiplier whose row sum fits int64): one reduction per output; null if a
    // row has none.
    const int32_t* qhat_rc = nullptr;  // [k_out][alpha]
    const GLBConvSrc* bconv_src = nullptr;  // [alpha]
    const GLBConvDst* bconv_dst = nullptr;  // [k_out]
    const int32_t* extra_w = nullptr;  // [k_out][extra]
    int extra = 0;
};

struct GLBConvPtrs {
    const int32_t* src_u[kGlKsMaxSrc];  // the split sources, then `extra` raw (re, im) rows
    const int32_t* src_v[kGlKsMaxSrc];
    int32_t* dst_u[kGlKsMaxQp];
    int32_t* dst_v[kGlKsMaxQp];
    int extra = 0;
};

struct GLSproutFoldArgs {
    const int32_t* sh_u[kGlMaxShadows];
    const int32_t* sh_v[kGlMaxShadows];
    int32_t* relift_u[kGlMaxShadows];
    int32_t* relift_v[kGlMaxShadows];
    GLShadowCrtConsts fc;
    int relift_count;
    uint32_t scale;  // the folded g is taken times scale modulo 2^sprout_bits
};

struct GLRationalRescaleArgs {
    int32_t coef[kGlMaxDrops][kGlKsMaxQp]{};
    int32_t chain_mont[kGlMaxDrops][kGlMaxDrops]{};
    uint64_t inv_q_mod_sprout[kGlMaxDrops]{};
    int32_t drop_correction_factor[kGlMaxDrops]{};
    int32_t drop_re_factor[kGlMaxDrops]{}, drop_im_factor[kGlMaxDrops]{};
    int32_t shift_coef_mont[kGlKsMaxQp]{};
};

struct GLSproutModDownArgs {
    int component_count = 2;
    bool odd_input = false;
    const GLRationalRescaleArgs* constants = nullptr;
    const int32_t* drop_u[2][kGlMaxDrops] = {};
    const int32_t* drop_v[2][kGlMaxDrops] = {};
    const int32_t* acc_sh_u[2][kGlMaxShadows] = {};
    const int32_t* acc_sh_v[2][kGlMaxShadows] = {};
    const int32_t* direct_sh_u[2][kGlMaxShadows] = {};
    const int32_t* direct_sh_v[2][kGlMaxShadows] = {};
    int32_t* corr_u[2][kGlKsMaxQp] = {};
    int32_t* corr_v[2][kGlKsMaxQp] = {};
    int32_t* shadow_u[2][kGlMaxShadows] = {};
    int32_t* shadow_v[2][kGlMaxShadows] = {};
    const GLModUpDst* shadow_dst = nullptr;
    GLShadowCrtConsts fold{};
    uint64_t phat_mod_sprout[kGlKsMaxSrc] = {};  // P/p_i modulo 2^sprout_bits
    // P^-1 mod 2^32, or a rescale's input scalar when the P bank is empty.
    uint64_t inv_p_mod_sprout = 1;
    uint64_t mask_new = 0;
    int32_t d_re_factor[kGlMaxDrops] = {};
    int32_t d_im_factor[kGlMaxDrops] = {};
    int32_t d_correction_factor[kGlMaxDrops] = {};
    int32_t d_q[kGlMaxDrops] = {};
    uint32_t d_q_inv[kGlMaxDrops] = {};
    int32_t finish_m_mont[kGlKsMaxQp] = {};
    int drop_pos[kGlMaxDrops] = {};
    int survivor_count = 0;
    int shadow_output_count = 0;
    int drop_count = 0;
    int grow_bits = 0;
    int shrink_bits = 0;
};

struct GLTailBConvArgs : GLBConvPtrs {
    GLSproutModDownArgs sprout;
    GLModUpPlan drop_plan;
    int comp = 0;
};

// A grafted ModUp digit: the bottom digit supplies y = g/U as the extra raw row and relifts g = y U to the shadows.
struct GLModUpFusedArgs : GLBConvPtrs {
    int32_t* sh_u[kGlMaxShadows] = {};
    int32_t* sh_v[kGlMaxShadows] = {};
    const GLModUpDst* sh_dst = nullptr;
    uint64_t dhat_mod_sprout[kGlKsMaxSrc] = {};
    uint64_t mask = 0;
    uint32_t u_mod_sprout = 0;
    int shadow_count = 0;
    const int32_t* fold_u[kGlMaxShadows] = {};
    const int32_t* fold_v[kGlMaxShadows] = {};
    GLShadowCrtConsts fold;
    uint32_t inv_u = 0;
};

// A dnum-4 ModUp, or four grafted tails (5.2 KB each), fit the 32 KB parameter space.
inline constexpr int kGlModUpDigitBatchMax = 4;

struct GLModUpDigitBatch {
    GLModUpFusedArgs args[kGlModUpDigitBatchMax];
    GLModUpPlan plans[kGlModUpDigitBatchMax];
};

void gl_device_modup_bconv_slice(
    const GLModUpDigitBatch& batch,
    size_t digit_count,
    const GLLimbTables* d_limbs,
    size_t elems,
    cudaStream_t stream);

__device__ __forceinline__ int2 gl_ks_resplit_value(
    int32_t re, int32_t im, const GLModUpDst& dst,
    const GLSModConst& c, bool montgomery = false) {
    const int32_t mont_re = montgomery ? re : smul(re, dst.r2, c.q, c.q_inv);
    const int32_t mont_im = montgomery ? im : smul(im, dst.r2, c.q, c.q_inv);
    const int32_t rooted_im = smul(mont_im, dst.i_root, c.q, c.q_inv);
    return {cnorm(mont_re + rooted_im, c.q),
            cnorm(mont_re - rooted_im, c.q)};
}

void launch_ks_bconv_blocked(std::span<const GLBConvPtrs> ptrs, std::span<const GLModUpPlan> plans,
                             const GLLimbTables* limbs, size_t elems, cudaStream_t stream, bool resplit = false,
                             std::span<const GLModDownEpilogue> finish = {});
void launch_ks_bconv_blocked(std::span<const GLTailBConvArgs> ptrs, std::span<const GLModUpPlan> plans,
                             const GLLimbTables* limbs, size_t elems, cudaStream_t stream);

struct GLKeyMultDigit {
    const int32_t* plane = nullptr;
    const int32_t* key_b = nullptr;
    const int32_t* key_a = nullptr;  // null: a Galois diagonal key's seeded half
    const int32_t* product_lhs = nullptr;
    const int32_t* product_rhs = nullptr;
    int32_t product_factor_mont = 0;
};

struct GLKeyMultDirect {
    const int32_t* l0 = nullptr;
    const int32_t* l1 = nullptr;
    const int32_t* r0 = nullptr;
    const int32_t* r1 = nullptr;
    const int32_t* c0 = nullptr;
    const int32_t* c1 = nullptr;
    int32_t factor_mont = 0;
    int32_t correction_mont = 0;
    int32_t constant_mont = 0;
    int32_t p_mont = 0;
    uint32_t square = 0;
};

// The host fills the widest; each launch packs its own, so fewer digits fit more targets.
template <size_t D>
struct GLKeyMultTargetT {
    GLKeyMultDigit digits[D];
    int32_t* out_b = nullptr;
    int32_t* out_a = nullptr;
    GLKeyMultDirect direct;
    uint32_t limb = 0;
    uint32_t source_w_step = 0;
    uint32_t add = 0;
    uint32_t seed_elem[D] = {};
};
using GLKeyMultTarget = GLKeyMultTargetT<kGlKsMaxDigits>;

void gl_device_keymult_launch(const std::vector<GLKeyMultTarget>& targets, int digit_count,
                              const GLLimbTables* limbs, size_t n, size_t phi, size_t extent, cudaStream_t stream,
                              uint32_t rhs_y_mask = ~uint32_t{0}, const GLKeySeedArgs* diagonal_seed = nullptr,
                              uint32_t first_tile = 0);

struct GLWBsgsTarget {
    const int32_t* digit[kGlKsMaxDigits]{};
    const int32_t* own_b = nullptr;
    const int32_t* own_a = nullptr;
    int32_t* final_b = nullptr;
    int32_t* final_a = nullptr;
    int32_t* giant_a[kGlWBsgsMaxNonzeroGiants]{};
    const int32_t* diagonals = nullptr;
    uint32_t limb = 0;
    uint32_t storage_pos = 0;
    uint32_t part = 0;
    int32_t p_mont = 0;
    uint32_t accumulate = 0;
};

struct GLWBsgsKeyView {
    const int32_t* storage = nullptr;
    size_t plane_words = 0;
    size_t qp_count = 0;
    size_t digit_count = 0;
    size_t baby_step_count = 0;
    uint32_t baby_key_storage_base = 0;
};

void launch_w_bsgs(const GLWBsgsTarget* targets, size_t count, const GLWBsgsKeyView& key,
                   const GLLimbTables* limbs, size_t active_digit_count, size_t tile_extent,
                   cudaStream_t stream, size_t n, size_t phi);

void launch_sprout_fold(const GLSproutFoldArgs* args, size_t count, const GLModUpDst* destinations,
    const GLLimbTables* limbs, size_t elems, cudaStream_t stream);

void launch_sprout_moddown(const GLSproutModDownArgs& args, const GLModUpPlan& p_plan,
                           const GLLimbTables* limbs, size_t elems, cudaStream_t stream, size_t n);

inline constexpr int kSigmaGatherBatchMaxPlanes = 160;
struct GLSigmaGatherPlanePair {
    int32_t* dst_u;
    int32_t* dst_v;
    const int32_t* src_u;
    const int32_t* src_v;
    int32_t minus_i = 0, plus_i = 0, q = 0;
    uint32_t q_inv = 0;
};

void launch_sigma_gather(const GLSigmaGatherPlanePair* pairs, size_t count, const uint32_t* code_u,
                         const uint32_t* code_v, size_t elems, size_t line_count, size_t y_begin,
                         const int32_t* const* replay_planes, const unsigned* replay_y, size_t replay_first,
                         size_t replay_limbs, size_t reflect_n = 0);

inline constexpr int kTauTile = 32;
inline constexpr int kTauRows = 8;
inline constexpr int kTauBatch = 128;

struct GLTauArgs {
    const int32_t* in_u;
    const int32_t* in_v;
    int32_t* out_u;
    int32_t* out_v;
    int32_t i_root;
    int32_t neg_i_root;
    int32_t q;
    uint32_t q_inv;
};

void launch_tau(const GLTauArgs* planes, size_t count, const uint32_t* w_src, size_t n, size_t phi);

}  // namespace cuda_gl
