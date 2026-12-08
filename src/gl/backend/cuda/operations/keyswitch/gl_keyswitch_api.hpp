#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <cuda_runtime_api.h>
#include <span>
#include <stdexcept>

#include "gl/context/gl_context_types.hpp"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "gl/context/gl_key_seed.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "runtime/gl_device_memory.hpp"
#include "runtime/gl_device_ciphertext.hpp"
#include "gl/ciphertext/gl_ciphertext.hpp"
#include "math/modular/smod.cuh"
#include "gl/parameters/gl_device_parameter_generation.hpp"
#include "math/ntt/cuda_gl_ntt_api.hpp"

namespace cuda_gl {

template <typename Pointer>
struct GLPlanePairs {
    std::vector<Pointer> u;
    std::vector<Pointer> v;

    GLPlanePairs() = default;
    explicit GLPlanePairs(size_t reserve_count) { reserve(reserve_count); }
    GLPlanePairs(std::vector<Pointer> u_planes,
                 std::vector<Pointer> v_planes)
        : u(std::move(u_planes)), v(std::move(v_planes)) {}

    void reserve(size_t count) {
        u.reserve(count);
        v.reserve(count);
    }
    void push_back(Pointer u_plane, Pointer v_plane) {
        u.push_back(u_plane);
        v.push_back(v_plane);
    }
    size_t size() const { return u.size(); }
    bool paired() const { return u.size() == v.size(); }
    bool valid(size_t count) const {
        return paired() && size() == count && std::find(u.begin(), u.end(), nullptr) == u.end() &&
            std::find(v.begin(), v.end(), nullptr) == v.end();
    }

    GLPlanePairs offset(size_t words) const {
        GLPlanePairs result(size());
        for (size_t i = 0; i < size(); ++i) {
            result.push_back(u[i] + words, v[i] + words);
        }
        return result;
    }
};

using GLConstPlanePairs = GLPlanePairs<const int32_t*>;
using GLMutablePlanePairs = GLPlanePairs<int32_t*>;

inline GLConstPlanePairs gl_device_read_only(const GLMutablePlanePairs& planes) {
    return {{planes.u.begin(), planes.u.end()}, {planes.v.begin(), planes.v.end()}};
}

class GLKeyswitchKey;
struct GLSproutKey;

struct GLKeyswitchComponent {
    GLMutablePlanePairs units;
    GLMutablePlanePairs shadows;

    GLKeyswitchComponent offset(size_t words) const { return {units.offset(words), shadows.offset(words)}; }
};

struct GLKeyswitchTerm {
    GLConstPlanePairs units, shadows;
    const GLKeyswitchKey* key = nullptr;
    const GLSproutKey* sprout = nullptr;
    double source_segment_bits = -1.0;

    GLKeyswitchTerm offset(size_t words) const {
        return {units.offset(words), shadows.offset(words), key, sprout, source_segment_bits};
    }
};

struct GLKeyswitchGeometry {
    std::vector<uint32_t> q_limbs;
    std::vector<uint32_t> p_limbs;
    std::vector<std::vector<uint32_t>> digits;
    std::vector<uint32_t> key_limbs;

    size_t q_count() const { return q_limbs.size(); }
    size_t p_count() const { return p_limbs.size(); }
    size_t qp_count() const { return q_limbs.size() + p_limbs.size(); }
    size_t digit_count() const { return digits.size(); }
    uint32_t table_limb(size_t pos) const {
        return pos < q_limbs.size() ? q_limbs[pos]
                                    : p_limbs[pos - q_limbs.size()];
    }
    uint32_t key_limb(size_t pos) const { return key_limbs.empty() ? table_limb(pos) : key_limbs[pos]; }
};

class GLKeyswitchKey {
  public:
    template <typename Part>
    GLKeyswitchKey(const GLNTTTables& tables,
                   const GLKeyswitchGeometry& geom,
                   const std::vector<const Part*>& parts,
                   const std::vector<size_t>& key_index_of_position,
                   GLDeviceBuffer destination = {});

    GLKeyswitchKey(const GLKeyswitchKey& src,
                   size_t digit_count,
                   const std::vector<size_t>& src_position_of_position);
    ~GLKeyswitchKey();

    GLKeyswitchKey(const GLKeyswitchKey&) = delete;
    GLKeyswitchKey& operator=(const GLKeyswitchKey&) = delete;

    size_t digit_count() const { return digit_count_; }
    size_t qp_count() const { return qp_count_; }
    size_t device_bytes() const {
        return owns_storage_ ? storage_bytes_ : 0;
    }
    size_t plane_words() const { return plane_words_; }
    const int32_t* plane(size_t digit, size_t pos, size_t comp, size_t part) const;
    bool seeded() const { return seeded_; }
    const GLKeySeed& seed() const { return seed_; }
    uint32_t seed_element(size_t digit, size_t pos, size_t part) const {
        const size_t storage_pos =
            src_position_.empty() ? pos : src_position_[pos];
        return gl_key_seed_elem(static_cast<uint32_t>(digit),
                                static_cast<uint32_t>(key_index_[storage_pos]),
                                /*comp=*/1u, static_cast<uint32_t>(part));
    }

  private:
    size_t digit_count_ = 0;
    size_t qp_count_ = 0;
    size_t plane_words_ = 0;
    size_t comp_count_ = 2;
    size_t storage_qp_count_ = 0;
    std::vector<size_t> src_position_;  // empty = identity
    std::vector<size_t> key_index_;
    bool seeded_ = false;
    GLKeySeed seed_;
    bool owns_storage_ = true;
    GLDeviceBuffer storage_owner_;
    int32_t* storage_ = nullptr;
    size_t storage_bytes_ = 0;
};

class GLWRotationKeys {
  public:
    GLWRotationKeys(
        const GLNTTTables& tables,
        const GLKeyswitchGeometry& geom,
        size_t baby_step_count,
        const std::vector<uint16_t>& rotation_steps,
        const std::vector<const MyVector<GLHybridSwitchKeyPart>*>& rotation_keys,
        const std::vector<size_t>& key_index_of_position);

    GLWRotationKeys(const GLWRotationKeys&) = delete;
    GLWRotationKeys& operator=(const GLWRotationKeys&) = delete;

    size_t baby_step_count() const { return baby_step_count_; }
    size_t digit_count() const { return digit_count_; }
    size_t qp_count() const { return qp_count_; }
    size_t p_count() const { return p_count_; }
    size_t device_bytes() const { return full_words_ * sizeof(int32_t); }
    GLWBsgsKeyView view() const;
    size_t position_for_table_limb(uint32_t limb) const;
    size_t storage_index_for_rotation(size_t step) const;
    std::unique_ptr<GLKeyswitchKey> full_key_for_rotation(
        size_t step, const GLKeyswitchGeometry& geom) const;
    const int32_t* full_plane_for_rotation(
        size_t step, size_t digit, uint32_t limb, size_t comp, size_t part) const;

  private:
    size_t rotation_count_ = 0;
    size_t baby_step_count_ = 0;
    size_t digit_count_ = 0;
    size_t qp_count_ = 0, p_count_ = 0;
    size_t phi_ = 0;
    size_t plane_words_ = 0;
    size_t full_words_ = 0;
    std::vector<uint32_t> table_limbs_;
    std::array<uint16_t, 256> rotation_storage_index_{};
    GLDeviceBuffer full_storage_owner_;
    int32_t* full_storage_ = nullptr;
    std::vector<std::unique_ptr<GLKeyswitchKey>> full_rotation_keys_;
};

class GLWScalarDiagonals {
  public:
    GLWScalarDiagonals(const GLKeyswitchGeometry& geom, std::vector<int32_t> centered_montgomery_diagonals);
    ~GLWScalarDiagonals();
    GLWScalarDiagonals(const GLWScalarDiagonals&) = delete;
    GLWScalarDiagonals& operator=(const GLWScalarDiagonals&) = delete;

    size_t qp_count() const { return qp_count_; }
    const int32_t* device_data() const { return storage_; }

  private:
    size_t qp_count_ = 0;
    GLDeviceBuffer storage_owner_;
    int32_t* storage_ = nullptr;
};

class GLScratchStack;

// The outermost scope allocates on its stream, nested scopes reuse it; a captured program keeps its buffer, so replays
// find the same addresses.
class GLScratch {
  public:
    GLScratch(GLScratchStack& stack, size_t bytes, cudaStream_t stream = nullptr);
    ~GLScratch();
    GLScratch(const GLScratch&) = delete;
    GLScratch& operator=(const GLScratch&) = delete;

    int32_t* data() const { return data_; }

  private:
    friend class GLScratchStack;
    GLScratchStack& stack_;
    GLScratch* outer_ = nullptr;
    GLDeviceBuffer owner_;
    int32_t* data_ = nullptr;
    size_t bytes_ = 0;
};

class GLScratchStack {
  public:
    int32_t* data(size_t bytes) const;

  private:
    friend class GLScratch;
    GLScratch* top_ = nullptr;
};

struct GLKeyswitchProduct {
    std::array<GLConstPlanePairs, 2> lhs, rhs, correction;
    std::array<GLMutablePlanePairs, 2> out;
    // Empty factor means an unscaled product; zero is a valid scaled coefficient.
    std::vector<int32_t> factor_mont, correction_mont, constant_mont;
    // Proven log2 bound of the scaled lhs[1]*rhs[1] sprout (negative: unset).
    double sprout_source_segment_bits = -1.0;
    double sprout_direct_segment_bits = -1.0;
    size_t rhs_y_extent = 0;
    bool square = false;
};

struct GLKeyswitchRescaleTail {
    size_t drop_count = 0;
    uint64_t factor = 1;
    size_t grow_bits = 0;
    size_t shrink_bits = 0;
};

struct GLRescaleTables;
struct GLKeyswitchPlan {
    bool add_a = false;
    GLDomain output = GLDomain::EvalXW;
    const GLKeyswitchRescaleTail* tail = nullptr;
    double direct_segment_bits = 0;
    GLDomain input = GLDomain::EvalXW, b_input = GLDomain::EvalXW;
    bool transpose = false;
    const GLModDownOutput* output_store = nullptr;
    const GLKeyswitchProduct* product = nullptr;
    const GLRescaleTables* bridge = nullptr;  // a plain product's tail grows a sprout on these shadows
};

// Output component c of a product: its Q planes, then its shadows.
inline GLKeyswitchComponent product_output(const GLKeyswitchProduct& product, size_t c, size_t qc) {
    const auto& out = product.out[c];
    return {{{out.u.begin(), out.u.begin() + qc}, {out.v.begin(), out.v.begin() + qc}},
            {{out.u.begin() + qc, out.u.end()}, {out.v.begin() + qc, out.v.end()}}};
}

using GLWBsgsScratch = std::array<GLMutablePlanePairs, kGlWBsgsMaxNonzeroGiants>;

struct GLWBsgsOperands {
    GLConstPlanePairs a;
    GLConstPlanePairs b;
    GLMutablePlanePairs out_b;
    GLMutablePlanePairs out_a;
    GLMutablePlanePairs final_b;
    GLMutablePlanePairs final_a;
};

struct GLKeyswitchData;
struct GLKeyswitchTables;

struct GLKeyswitchSprout {
    std::vector<uint32_t> shadows;
    size_t sprout_bits = 0;
};

std::unique_ptr<GLKeyswitchData> make_keyswitch_data(
    const GLNTTTables& tables, GLKeyswitchGeometry geometry,
    GLScratchStack& workspace, size_t transient_budget, size_t tile_extent = 0,
    size_t requested_limb_batches = 0, bool big_output_accumulators = false,
    std::map<size_t, std::shared_ptr<GLKeyswitchTables>>* prepared = nullptr,
    GLKeyswitchSprout sprout = {}, bool galois_tiles = false);

// The baby and giant arenas alias (sequential phases).
size_t hoisted_keyswitch_workspace_bytes(
    const GLKeyswitchData& baby, const GLKeyswitchData& giant, size_t baby_step_count,
    const GLWRotationKeys& key);
void keyswitch_input_staging(
    GLKeyswitchData& data, std::vector<int32_t*>& u, std::vector<int32_t*>& v);

// A product's outputs are product_output; its term holds lhs[1] and the (sprout) relinearization key.
void small_keyswitch(
    GLKeyswitchData& data, const GLKeyswitchTerm& term,
    const GLKeyswitchComponent& b, const GLKeyswitchComponent& a,
    const GLKeyswitchPlan& plan = {}, cudaStream_t stream = nullptr);
// A bridge (plan.bridge) accumulates in b, a and grows the sprout of direct_b, direct_a in the given workspace.
void big_keyswitch(
    GLKeyswitchData& data, const std::vector<GLKeyswitchTerm>& terms,
    const GLKeyswitchComponent& b, const GLKeyswitchComponent& a,
    const GLKeyswitchPlan& plan = {}, cudaStream_t stream = nullptr, int32_t* base = nullptr, size_t bits = 0,
    const GLKeyswitchComponent* direct_b = nullptr, const GLKeyswitchComponent* direct_a = nullptr);
void hoisted_baby(GLKeyswitchData& baby, int32_t* base, const GLWBsgsOperands& operands,
                  bool source_eval_w, const GLWRotationKeys& key, const GLWScalarDiagonals& diagonals,
                  const GLWBsgsScratch& scratch, cudaStream_t stream = nullptr);
void hoisted_giants(GLKeyswitchData& giant, int32_t* base, const GLWBsgsOperands& operands,
                    const GLWRotationKeys& key, const GLWBsgsScratch& scratch,
                    const GLKeyswitchRescaleTail* fused_tail, GLDomain output = GLDomain::EvalXW,
                    cudaStream_t stream = nullptr);

inline uint64_t gl_host_bconv_mul_mod(uint64_t a, uint64_t b, uint64_t q) {
    return static_cast<uint64_t>(
        (static_cast<unsigned __int128>(a) * b) % q);
}

inline int32_t gl_host_bconv_r_factor(uint64_t value,
                                      const GLHostMont& mont) {
    return gl_host_centered(
        gl_host_bconv_mul_mod(value % mont.q, mont.r_mod, mont.q), mont.q);
}

inline GLModUpDst gl_host_make_modup_dst(
    const GLNTTTables& tables, uint32_t limb) {
    const uint64_t p = tables.modulus(limb);
    const GLSplitModulusInfo& split = tables.split_info(limb);
    const GLHostMont& mont = tables.host_mont(limb);
    GLModUpDst dst{};
    dst.limb = limb;
    dst.p = static_cast<uint32_t>(p);
    dst.barrett_m = ~uint64_t{0} / p;
    dst.i_root = gl_host_to_mont_centered(split.i_root, mont);
    dst.r2 = tables.smod(limb).r2;
    return dst;
}

struct GLBConvExtra {
    std::vector<uint64_t> weights;
    uint64_t bound;
};

class GLModUpDigitTables {
  public:
    // A grafted bottom digit (basis 2^bottom_sprout_bits U) adds its sprout term y = g/U as an extra row of weight
    // [U]_t.
    GLModUpDigitTables(const GLNTTTables& tables,
                       const std::vector<uint32_t>& src_limbs,
                       const std::vector<uint32_t>& dst_limbs,
                       size_t bottom_sprout_bits = 0,
                       std::vector<GLBConvExtra> extras = {});
    ~GLModUpDigitTables();

    GLModUpDigitTables(const GLModUpDigitTables&) = delete;
    GLModUpDigitTables& operator=(const GLModUpDigitTables&) = delete;

    const std::vector<uint64_t>& source_product_mod_dst() const {
        return source_product_mod_dst_;
    }

    const GLModUpPlan& device_plan() const { return plan_; }
    struct Rows {
        std::vector<int32_t> qhat_rc, extra_w;
        std::vector<GLBConvDst> dst;
        bool certified = false;
    };
    Rows certify(std::vector<std::vector<uint64_t>> extra_weights) const;

  private:

    std::vector<uint64_t> source_product_mod_dst_;
    GLModUpPlan plan_{};
    std::vector<GLDeviceBuffer> owned_;
    const GLNTTTables* tables_ = nullptr;
    std::vector<uint32_t> dst_limbs_;
    std::vector<uint64_t> src_moduli_, dst_moduli_, extra_bounds_;
    std::vector<int32_t> qhat_r_;
};

static_assert(kGlMaxDrops == kGlDeviceMaxDrops && kGlKsMaxDigits == kGlDeviceMaxDigits && kGlKsMaxSrc == kGlDeviceMaxP &&
                  kGlKsMaxQp == kGlDeviceMaxQp, "kernel bounds");

struct GLModDownComponent {
    GLMutablePlanePairs accumulator;
    GLMutablePlanePairs correction;
    GLMutablePlanePairs output;
    bool add = false;
};

using GLModDownOperands = std::array<GLModDownComponent, 2>;

struct GLBConvPtrs;

enum class GLModDownTransform { kXW, kWX, kW, kNone, kConvertedXW };

// Sources are centered split Montgomery coefficients; epilogues are ordered by component, target limb, part.
void gl_device_moddown(
    std::span<const GLBConvPtrs> stages, const GLModUpPlan& plan,
    const std::vector<uint32_t>& target_limbs,
    const std::vector<GLModDownEpilogue>& epilogues,
    const GLNTTTables& tables, size_t y_extent, cudaStream_t stream,
    GLModDownTransform transform, std::span<const GLPlaneRef> forward = {});

struct GLSproutKey {
    GLSproutKey(const GLNTTTables& tables, GLKeyswitchGeometry geometry,
                  std::vector<uint32_t> shadows, size_t sprout_bits,
                  const GLKeyswitchKey& key,
                  const MyVector<GLSproutKeyPart>& parts, const GLSproutKey* shared = nullptr);

    const GLNTTTables* tables;
    GLKeyswitchGeometry geometry;
    std::vector<uint32_t> shadows;
    size_t sprout_bits, plane_words;
    const GLKeyswitchKey* key = nullptr;
    std::shared_ptr<std::vector<GLDeviceBuffer>> storage;
    const MyVector<GLSproutKeyPart>* source_parts = nullptr;
    bool owns_storage = true;

    void prepare(size_t shadow_count) const;
    size_t device_bytes() const {
        return owns_storage ? std::count_if(storage->begin(), storage->end(), [](const auto& p) { return bool(p); }) *
                                  4 * plane_words * sizeof(int32_t) : 0;
    }
    const int32_t* plane(size_t digit, size_t shadow, size_t comp, size_t part) const {
        return static_cast<const int32_t*>((*storage)[digit * shadows.size() + shadow].get()) +
            (comp * 2 + part) * plane_words;
    }
};

class GLDeviceContext;
struct GLAffineRescalePlane;

std::shared_ptr<GLRescaleTables> gl_device_make_rescale_tables(
    const GLNTTTables& tables, std::vector<uint32_t> units,
    std::vector<uint32_t> shadows);
size_t gl_device_rescale_scratch_bytes(GLDeviceContext& ctx, size_t level, size_t y_extent, size_t components = 2);
void gl_device_rational_rescale(
    GLDeviceContext& ctx, size_t level, size_t sprout_bits, size_t drops, size_t grow, size_t shrink,
    const std::vector<GLKeyswitchComponent>& components,
    size_t y_extent, uint64_t scalar_a = 1, uint64_t scalar_b = 1,
    cudaStream_t stream = nullptr, std::span<const GLAffineRescalePlane> affine = {}, double source_bits = -1.0);
// Folds the shadows' certified prefix to g times scalar modulo 2^sprout_bits and rewrites every shadow.
void gl_device_fold_shadows(
    GLDeviceContext& ctx, size_t level, size_t sprout_bits, double source_bits,
    std::span<const GLKeyswitchComponent> components, size_t y_extent, uint64_t scalar = 1);

inline void validate_keyswitch_product(const GLKeyswitchProduct& p, size_t count,
                             bool scaled, size_t out_count = 0) {
    bool ok = count != 0;
    const bool correction = !p.correction[0].u.empty();
    for (size_t c = 0; c < 2; ++c) {
        ok &= p.lhs[c].valid(count) && p.rhs[c].valid(count) && p.out[c].valid(out_count ? out_count : count) &&
              p.correction[c].valid(correction ? count : 0);
    }
    ok &= (p.factor_mont.size() == count || (!scaled && p.factor_mont.empty())) &&
          p.correction_mont.size() == (correction ? count : 0) &&
          (p.constant_mont.size() == count || (!scaled && p.constant_mont.empty()));
    if (!ok) throw std::invalid_argument("keyswitch product: invalid plane/affine shape");
}

}  // namespace cuda_gl
