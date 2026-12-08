#ifndef CUDA_GL_DEVICE_API_HPP
#define CUDA_GL_DEVICE_API_HPP

#include "runtime/gl_device_require.hpp"
#include "gl/parameters/gl_device_parameter_generation.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

#include "gl/ciphertext/gl_ciphertext.hpp"
#include "gl/context/gl_context_types.hpp"
#include "operations/arith/gl_device_product.hpp"
#include "operations/arith/gl_device_affine.hpp"
#include "runtime/gl_device_ciphertext.hpp"
#include "runtime/gl_device_memory.hpp"
#include "math/ntt/ntt_tables.hpp"

class GLHostContext;

namespace cuda_gl {
// Mod1: cos(2 pi x) at the Chebyshev nodes on [-K, K] / 2^double_angle, then double_angle double-angle steps.
struct GLMod1Parameters {
    size_t level_q = 0;
    size_t log_scale = 0;
    size_t double_angle = 0;
    double q_diff = 1.0;
    double sqrt2pi = 1.0;
    double cosine_offset = 0.0;
    std::vector<double> chebyshev;  // even terms only, times sqrt2pi
};
struct GLModUpDst;

struct GLKeyswitchData;
struct GLModDownOutput;
class GLScratchStack;
class GLKeyswitchKey;
class GLWRotationKeys;

struct GLChain;
struct GLRescaleTables;
struct GLSproutKey;
struct GLResidueOperand;
struct GLRescalePlan;

struct GLCiphertextMetadata {
    size_t level = 0;
    long double scale = 0.0L;
    long double logical_scale = 0.0L;

    size_t sprout_limb_count = 0;
    uint8_t sprout_bits = 0;
    // The shadows hold g = c mod 2^sprout_bits with |g| < 2^sprout_segment_bits.
    double sprout_segment_bits = -1.0;
    GLExactScale exact_scale;
    size_t shadow_base_slot = 0;
    size_t shadow_slots = 0;

    size_t side_limb_count = 0;
    size_t side_base_slot = 0;
    size_t side_slot(size_t j) const { return side_base_slot + j; }
    void relabel(long double new_scale) { scale = new_scale; logical_scale = 0; exact_scale = {}; }

    bool state_known = false;
    GLDomain domain = GLDomain::EvalXYW;
    GLMessageEncodingState message_state = GLMessageEncodingState::xyw();

    void set_state(GLDomain new_domain, GLMessageEncodingState new_state) {
        state_known = true;
        domain = new_domain;
        message_state = new_state;
    }
    void inherit_state(const GLCiphertextMetadata& src) {
        state_known = src.state_known;
        domain = src.domain;
        message_state = src.message_state;
    }

    size_t limb_count() const { return level + 1; }
    double active_sprout_segment_bits() const {
        if (sprout_limb_count == 0 || sprout_bits == 0) return 0.0;
        gl_device_require<std::logic_error>((sprout_segment_bits >= 0.0) && std::isfinite(sprout_segment_bits),
            "active GPU ciphertext has no proven graft segment bound");
        return sprout_segment_bits > static_cast<double>(sprout_bits)
            ? sprout_segment_bits
            : static_cast<double>(sprout_bits);
    }
    void mark_sprout_folded() { sprout_segment_bits = sprout_limb_count == 0 || sprout_bits == 0 ? 0.0 : sprout_bits; }
};

struct GLDeviceCiphertext : GLCiphertextMetadata {
    std::vector<std::unique_ptr<GLDevicePoly3D>> comps;
    size_t shadow_slot(size_t c, size_t j) const {
        return comps[c]->limb_count() - shadow_slots + j;
    }
    size_t comp_count() const { return comps.size(); }
};

void gl_device_require_state(const GLDeviceCiphertext& ct,
                             GLDomain domain,
                             GLMessageEncodingState message_state,
                             const char* who);

struct GLDevicePlaintext {
    size_t level = 0;
    long double scale = 0.0L;
    GLDomain domain = GLDomain::EvalXYW;  // EvalXYW or EvalXW
    int broadcast = 0;  // [Y][W] (1: constant across X) or [Y][X] (2: across W)
    double sprout_bits = -1;  // its shadows' centering width (unset: the top sprout bits)
    std::unique_ptr<GLDevicePoly3D> poly;
    std::unique_ptr<GLDevicePoly3D> shadow;
    std::shared_ptr<void> staged;
    size_t staged_bytes = 0;
};

struct GLResidueOperand {
    GLResidueOperand() = default;
    GLResidueOperand(const GLResidueOperand&) = delete;
    GLResidueOperand& operator=(const GLResidueOperand&) = delete;
    GLResidueOperand(GLResidueOperand&&) noexcept = default;
    GLResidueOperand& operator=(GLResidueOperand&&) noexcept = default;

    size_t level = 0;
    long double scale = 0.0L;
    size_t n = 0;
    size_t w_extent = 1;  // 1: one matrix for every W point; phi: one per W point
    size_t unit_count = 0;
    size_t shadow_count = 0;
    GLDeviceBuffer data_owner;

    size_t slot_count() const { return unit_count + shadow_count; }
    size_t bytes() const { return slot_count() * 2 * w_extent * n * n * sizeof(int32_t); }
    int32_t* matrix(size_t slot, size_t part) const {
        return data() + (slot * 2 + part) * w_extent * n * n;
    }

    int32_t* data() const { return static_cast<int32_t*>(data_owner.get()); }
};

inline constexpr size_t kGlDenseToSparsePUnits = 2;

struct GLHostCiphertext {
    MyVector<MyVector<GLPoly3D>> components;
    size_t level = 0;
    GLExactScale exact_scale;
    long double scale = 0.0L;
    GLMessageEncodingState message_encoding;
    std::uint8_t sprout_bits = 0;
};

class GLDeviceContext {
public:
    static constexpr size_t kMod1SliceExtent = 2;
    static size_t bootstrap_mod1_extent() { return gl_device_small_l2() ? 16 : kMod1SliceExtent; }
    explicit GLDeviceContext(const GLParamsConfig& desc);
    ~GLDeviceContext();
    GLDeviceContext(const GLDeviceContext&) = delete;
    GLDeviceContext& operator=(const GLDeviceContext&) = delete;

    // Resource creation is restricted to context construction; execution is lookup-only.
    void require_preparing(const char* resource) const;
    const GLParamsConfig& desc() const { return desc_; }
    GLHostContext& host() { return *cpu_context_; }
    const GLHostContext& host() const { return *cpu_context_; }
    const GLParams& params() const;
    GLNTTTables& tables();
    size_t n() const { return n_; }
    size_t phi() const { return phi_; }
    size_t d2s_q_units() const { return params().getDenseToSparseQUnits(); }
    // The EvalMod entry modulus: q0's d2s_q_units() primes, sprout-free.
    uint64_t entry_modulus() const {
        uint64_t q = 1;
        for (size_t u = 0; u < d2s_q_units(); ++u) q *= q_moduli()[u];
        return q;
    }
    size_t max_level() const { return q_moduli().size() - 1; }
    const std::vector<uint64_t>& q_moduli() const;
    const std::vector<uint64_t>& p_moduli() const { return p_moduli_; }
    size_t shadow_table_base() const { return q_moduli().size() + p_moduli_.size(); }
    size_t side_table_base() const { return q_moduli().size(); }
    size_t shadow_count() const;
    uint32_t table_limb_of_slot(const GLDeviceCiphertext& ct, size_t slot) const {
        if (slot < ct.limb_count()) {
            return static_cast<uint32_t>(slot);
        }
        if (ct.side_limb_count > 0 && slot >= ct.side_base_slot &&
            slot < ct.side_base_slot + ct.side_limb_count) {
            return static_cast<uint32_t>(side_table_base() + (slot - ct.side_base_slot));
        }
        if (ct.shadow_slots > 0 && ct.shadow_base_slot > 0 && slot >= ct.shadow_base_slot) {
            return static_cast<uint32_t>(shadow_table_base() + (slot - ct.shadow_base_slot));
        }
        const size_t shadow_first = ct.side_base_slot + ct.side_limb_count;
        return static_cast<uint32_t>(
            shadow_table_base() +
            (slot - (ct.side_limb_count > 0 ? shadow_first : ct.limb_count())));
    }

    [[nodiscard]] std::vector<std::pair<std::string, size_t>> key_bytes_by_kind() const;

    std::shared_ptr<void>& mod1_k1_cache_slot();
    void release_replay_programs();
    std::shared_ptr<void>& bootstrap_cache_slot();
    size_t chain_output_level() const;
    uint32_t main_table_limb(uint32_t limb) const;

    GLDevicePlaintext encode(const MyVector<Matrix>& input, size_t level,
                             long double scale, GLDomain domain = GLDomain::EvalXYW);
    GLDevicePlaintext encode_slice(const MyVector<MyVector<Complex>>& columns, size_t level, long double scale);
    GLDeviceCiphertext encrypt_u32(
        const MyVector<Matrix>& input, size_t level,
        GLMessageEncodingState message_encoding = GLMessageEncodingState::xyw(),
        std::uint64_t seed = 0,
        std::optional<std::uint8_t> requested_sprout_bits = std::nullopt,
        long double scale = 0.0L);  // 0: the context's application scale
    GLHostCiphertext encrypt_host(
        const MyVector<Matrix>& input, size_t level,
        GLMessageEncodingState message_encoding = GLMessageEncodingState::xyw(),
        std::uint64_t seed = 0,
        std::optional<std::uint8_t> requested_sprout_bits = std::nullopt,
        long double scale = 0.0L);
    GLDeviceCiphertext upload(GLHostCiphertext&& host);
    GLHostSliceCiphertext download_y_slice(const GLDeviceCiphertext& ct);
    MyVector<Matrix> decrypt(const GLDeviceCiphertext& ct);

    enum class SigmaOp {
        Conjugate,
        SlotwiseConjugate,
        RotateX,
        RotateW
    };
    struct SigmaLut;
    const SigmaLut& sigma_lut(SigmaOp op, int64_t step);
    GLKeyswitchData& keyswitch_at(size_t level, size_t extent, size_t sprout_bits = 0,
                                  bool big = false, bool w_bsgs = false);
    GLScratchStack& scratch();
    // A quarter of the device memory pool's cap, so tilings scale with the GPU.
    size_t transient_budget() const;
    // Shared, since captured programs replay in order on one stream.
    GLDeviceBuffer graph_scratch(size_t bytes);
    size_t graph_scratch_bytes() const;
    const GLKeyswitchKey& op_key(SigmaOp op, int64_t step, size_t level);
    const GLKeyswitchKey& relin_key(size_t level);
    GLKeyswitchData& dense_to_sparse_keyswitch_at(size_t y_extent);
    static constexpr size_t kDenseToSparseTile = 32;
    const GLKeyswitchKey& dense_to_sparse_key();
    const GLKeyswitchKey& conj_transpose_key(size_t level);
    const GLKeyswitchKey& bootstrap_transpose_key(bool sparse);
    GLKeyswitchData& bootstrap_transpose_driver(bool sparse, size_t extent = 0);
    const GLKeyswitchKey& ctct_matmul_key(size_t level);
    const uint32_t* tau_tables();
    const GLSproutKey& sprout_relin_key(size_t level, size_t sprout_bits);
    const GLSproutKey& sprout_op_key(SigmaOp op, int64_t step, size_t level, size_t sprout_bits);
    GLRescaleTables& rescale_tables_at(size_t level);
    GLWRotationKeys& w_rotation_keys();
  private:
    struct Impl;
    const GLSproutKey& sprout_key(int family, int64_t step, size_t level, size_t sprout_bits);
    std::unique_ptr<GLNTTTables> make_chain_tables(const std::vector<uint32_t>& q_limbs);
    void prepare_levels(size_t first, std::map<size_t, std::set<size_t>> graft_levels);
    void prepare_chain_view(size_t output_level);
    friend class GLChainScope;
    GLParamsConfig desc_;
    size_t n_ = 0, phi_ = 0;
    std::vector<uint64_t> p_moduli_;
    std::unique_ptr<GLHostContext> cpu_context_;
    std::unique_ptr<Impl> impl_;
};

class GLChainScope {
public:
    GLChainScope(GLDeviceContext& ctx, size_t output_level);
    ~GLChainScope();
    GLChainScope(const GLChainScope&) = delete;
    GLChainScope& operator=(const GLChainScope&) = delete;
private:
    GLDeviceContext::Impl& impl_;
    GLChain* previous_;
};

size_t gl_device_prepare_automorphism(GLDeviceContext& ctx, size_t level, uint8_t sprout_bits,
    GLDeviceContext::SigmaOp op, int64_t step, size_t y_extent);
size_t gl_device_prepare_ctct_matmul(GLDeviceContext& ctx, size_t level, uint8_t sprout_bits);
size_t gl_device_prepare_conjugate_transpose(GLDeviceContext& ctx, size_t level, uint8_t sprout_bits);
void gl_device_rotate_x_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, int64_t step);
void gl_device_rotate_w_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, int64_t step);

void gl_device_add_plain_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLDevicePlaintext& pt);
void gl_device_add_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& dst, const GLDeviceCiphertext& rhs, bool subtract = false);
void gl_device_mult_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& lhs,
                            const GLDeviceCiphertext& rhs);

// Relinearizes a three-component EvalXW ciphertext, then takes the step's rescale if one is given.
void gl_device_relin_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLRescaleStep* step = nullptr);
void gl_device_add_real_constant_eval_xw_inplace(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& ct,
    double constant,
    long double scalar_scale);
void gl_device_multiply_integer_scalar_eval_xw_inplace(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& ct,
    uint64_t scalar,
    long double output_scale);

void gl_device_affine_broadcast_k1_eval_xw_inplace(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& full,
    bool add,
    const GLDeviceCiphertext& scalar_k1,
    int sign);

size_t gl_device_mod1_tile_workspace_bytes(GLDeviceContext& ctx, size_t input_level,
                                           const GLRescalePlan& rescale_plan);

void gl_device_mod1_evaluate_complex_k1_eval_xw_inplace(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& ct,
    const GLMod1Parameters& params,
    double output_scaling,
    const GLRescalePlan& rescale_plan,
    bool real_only = false,
    GLDeviceCiphertext* imag_out = nullptr, bool conjugated_input = false);

void gl_device_eval_cheb_xw_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, std::span<const double> coefficients,
    const GLRescalePlan& rescale_plan, bool parts = false, GLDeviceCiphertext* conjugate = nullptr);

GLDeviceCiphertext gl_device_clone(GLDeviceContext& ctx, const GLDeviceCiphertext& src);
void gl_device_copy_into(GLDeviceCiphertext& dst, const GLDeviceCiphertext& src);
GLDeviceCiphertext gl_device_row_sum_eval_xw(GLDeviceContext& ctx, const GLDeviceCiphertext& src);
GLDeviceCiphertext gl_device_broadcast_k1_eval_xw(GLDeviceContext& ctx, const GLDeviceCiphertext& src);
// One Y slice out of a full ciphertext, or into a zero one (to_full).
GLDeviceCiphertext gl_device_copy_y_tile(GLDeviceContext& ctx, const GLDeviceCiphertext& src, size_t y, bool to_full);
void gl_device_dense_to_sparse_eval_w_to_coeff_inplace(
    GLDeviceContext& ctx, GLDeviceCiphertext& ct);
void gl_device_matmul_gemm_coeff_inplace(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& ct,
    const GLResidueOperand& op);
// Any domain, plain or grafted; see GLRescaleStep.
void gl_device_rescale_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLRescaleStep& step,
                               uint64_t scalar = 1);
GLResidueOperand gl_device_matmul_operator_from_polys(GLDeviceContext& ctx, const MyVector<GLPoly3D>& polys,
                                                      size_t level, long double scale);

void gl_device_slotwise_conjugate_inplace(GLDeviceContext& ctx,
                                          GLDeviceCiphertext& ct);

void gl_device_eval_y_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, bool inverse);
void gl_device_conjugate_evalxw_inplace(GLDeviceContext& ctx,
                                        GLDeviceCiphertext& ct);
void gl_device_conjugate_evalxw_tile_replay(
    GLDeviceContext& ctx, GLDeviceCiphertext& dst, const GLDeviceCiphertext& src,
    const int32_t* const* source_planes, const unsigned* y_index, const GLModDownOutput* output_store = nullptr);

void gl_device_project_sprout_inplace(GLDeviceContext& ctx,
                                      GLDeviceCiphertext& ct,
                                      uint8_t target_sprout_bits);
// One prime up onto a sprout-free modulus: c q_(l+1) / 2^s, rounded on the shadows.
void gl_device_lift_sprout_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct);

void gl_device_cts_aks_transpose(GLDeviceContext& ctx, GLDeviceCiphertext& ct);
void gl_device_stc_ghs_transpose(GLDeviceContext& ctx, GLDeviceCiphertext& ct);
// The output is EvalW.
void gl_device_conj_transpose_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct);
}  // namespace cuda_gl

#endif  // CUDA_GL_DEVICE_API_HPP
