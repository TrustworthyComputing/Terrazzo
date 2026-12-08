#include <algorithm>
#include "operations/keyswitch/gl_device_keyswitch.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/core/gl_device_operation_internal.hpp"
#include "operations/keyswitch/gl_keyswitch_host_utils.hpp"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "runtime/gl_device_plane_ops.hpp"

namespace cuda_gl {
namespace {

const GLKeyswitchKey& small_key(GLDeviceContext& ctx, size_t level, GLKeyswitchKeySpec key) {
    return key.kind == GLKeyswitchKind::Relin ? ctx.relin_key(level)
                                  : ctx.op_key(key.op, key.step, level);
}
const GLKeyswitchKey& big_key(GLDeviceContext& ctx, size_t level, GLKeyswitchKeySpec key) {
    return key.kind == GLKeyswitchKind::Matmul ? ctx.ctct_matmul_key(level)
                                   : ctx.conj_transpose_key(level);
}
const GLSproutKey& extended_key(GLDeviceContext& ctx, size_t level,
                                 size_t sprout_bits, GLKeyswitchKeySpec key) {
    return key.kind == GLKeyswitchKind::Relin ? ctx.sprout_relin_key(level, sprout_bits)
                                                 : ctx.sprout_op_key(key.op, key.step, level, sprout_bits);
}
bool big(GLKeyswitchKeySpec key) {
    return key.kind == GLKeyswitchKind::ConjugateTranspose || key.kind == GLKeyswitchKind::Matmul;
}

size_t driver_extent(const GLDeviceContext& ctx, size_t level, size_t sprout_bits, size_t extent,
                     GLKeyswitchKeySpec key) {
    return extent == ctx.n() && !big(key) ? gl_device_keyswitch_tile(ctx, level, sprout_bits) : extent;
}
}  // namespace

GLKeyswitchInput gl_device_keyswitch_input(const GLDeviceCiphertext& shape, GLDevicePoly3D& poly, GLKeyswitchKeySpec key) {
    return {gl_device_mutable_plane_pairs(poly, shape.limb_count()),
        gl_device_mutable_plane_pairs(poly, shape.sprout_limb_count,
                                      shape.sprout_limb_count ? poly.limb_count() - shape.shadow_slots : 0), key,
        big(key) ? -1.0 : shape.active_sprout_segment_bits()};
}
GLKeyswitchInput gl_device_keyswitch_input(GLMutablePlanePairs planes, size_t units, GLKeyswitchKeySpec key) {
    gl_device_require(planes.paired() && units <= planes.size(), "keyswitch staging shape mismatch");
    GLKeyswitchInput result{{}, {}, key};
    for (size_t i = 0; i < planes.size(); ++i)
        (i < units ? result.units : result.shadows).push_back(planes.u[i], planes.v[i]);
    return result;
}

// At most 128 slices of 128 x 256 words, so a tile's working set stays in L2.
size_t gl_device_keyswitch_tile(const GLDeviceContext& ctx, size_t level, size_t sprout_bits) {
    const size_t positions = level + 1 + ctx.p_moduli().size() + (sprout_bits ? ctx.shadow_count() : 0);
    size_t tile = 8;
    while (tile > 1 && tile * positions * ctx.n() * ctx.phi() > size_t{128} * 128 * 256) tile /= 2;
    return tile;
}

size_t gl_device_prepare_keyswitch(GLDeviceContext& ctx, size_t level, size_t sprout_bits,
               size_t y_extent, GLKeyswitchKeySpec key) {
    if (big(key) && sprout_bits)
        return gl_device_prepare_grafted_galois(ctx, level, sprout_bits, key.kind == GLKeyswitchKind::Matmul);
    y_extent = driver_extent(ctx, level, sprout_bits, y_extent, key);
    if (sprout_bits) (void)extended_key(ctx, level, sprout_bits, key);
    else if (big(key)) (void)big_key(ctx, level, key);
    else (void)small_key(ctx, level, key);
    return ctx.keyswitch_at(level, y_extent, sprout_bits, big(key)).scratch_bytes;
}

GLMutablePlanePairs gl_device_keyswitch_staging(
    GLDeviceContext& ctx, const GLDeviceCiphertext& ct) {
    const size_t extent = ct.comps[0]->y_extent();
    GLMutablePlanePairs result;
    keyswitch_input_staging(ctx.keyswitch_at(ct.level, extent, ct.sprout_bits), result.u, result.v);
    return result;
}

void gl_device_run_keyswitch(GLDeviceContext& ctx, GLDeviceCiphertext& out, std::span<const GLKeyswitchInput> terms,
         const GLRescaleStep* step, bool add_a, GLDevicePoly3D* b, const GLModDownOutput* output_store) {
    gl_device_require(!step || (step->target_level <= out.level && step->prescale), "keyswitch: invalid rescale step");
    const size_t drops = step ? out.level - step->target_level : 0;
    const int64_t shift = step ? int64_t(out.sprout_bits) - step->target_sprout_bits : 0;
    const GLRationalRescale rational(ctx, out, drops, shift);
    gl_device_require(!terms.empty() && (out.comp_count() == 2 || out.comp_count() == 3) && out.side_limb_count == 0,
            "keyswitch: invalid output or terms");
    gl_device_validate_rescale(ctx, out, 0, 0);
    const size_t y_extent = out.comps[0]->y_extent();
    const bool is_big = big(terms.front().key);
    gl_device_require(!output_store || (!is_big && !out.sprout_bits && out.comps[0]->is_tile() && !step),
        "keyswitch output store requires a plain tile without a rescale");
    gl_device_require(!is_big || !out.comps[0]->is_tile(), "keyswitch: big sum requires full planes");
    const size_t limbs = out.limb_count(), shadows = out.sprout_limb_count;
    size_t bytes = 0;
    for (const auto& term : terms) {
        gl_device_require(big(term.key) == is_big && term.units.valid(limbs) && term.shadows.valid(shadows),
                "keyswitch: inconsistent term geometry");
        bytes = std::max(bytes, gl_device_prepare_keyswitch(ctx, out.level, out.sprout_bits, y_extent,
                                        term.key));
    }
    gl_device_require_sprout_capacity(ctx, out.active_sprout_segment_bits() + rational.grow,
                                  "keyswitch rational rescale");
    gl_device_require(is_big || terms.size() == 1, "keyswitch: one small term");
    GLScratch memory(ctx.scratch(), bytes);
    auto destination_b = gl_device_keyswitch_component(out, 0);
    auto destination_a = gl_device_keyswitch_component(out, 1);
    if (b) {
        auto view = gl_device_keyswitch_input(out, *b);
        destination_b.units = std::move(view.units);
        destination_b.shadows = std::move(view.shadows);
    }
    const bool bridge = is_big && out.sprout_bits;
    // Fused: at most two drops, no ModDown-first step, no grafted prescale, no plain sprout change.
    const bool fused = !bridge && !is_big && drops && drops <= kGlMaxDrops && !step->moddown_before_drop &&
        (out.sprout_bits ? ctx.p_moduli().size() <= kGlKsMaxSrc && step->prescale == 1 : shift == 0);
    const uint64_t factor = fused ? step->prescale : 1;
    const GLKeyswitchRescaleTail rescale{fused ? drops : 0, factor, fused ? rational.grow : 0,
        fused ? rational.shrink : 0};
    if (bridge) {
        gl_device_grafted_galois(ctx, out.level, out.sprout_bits, terms, destination_b, destination_a, add_a);
        out.mark_sprout_folded();
    } else if (is_big) {
        std::vector<GLKeyswitchTerm> inputs;
        for (const auto& term : terms)
            inputs.push_back({gl_device_read_only(term.units), {}, &big_key(ctx, out.level, term.key)});
        big_keyswitch(ctx.keyswitch_at(out.level, y_extent, 0, true), inputs, destination_b, destination_a,
                      {.add_a = add_a});
    } else {
        const size_t tile = driver_extent(ctx, out.level, out.sprout_bits, y_extent, terms.front().key);
        const GLKeyswitchInput& term = terms.front();
        const GLSproutKey* sprout = out.sprout_bits ? &extended_key(ctx, out.level, out.sprout_bits, term.key) : nullptr;
        const GLKeyswitchTerm input{gl_device_read_only(term.units), gl_device_read_only(term.shadows),
            sprout ? sprout->key : &small_key(ctx, out.level, term.key), sprout, term.source_segment_bits};
        GLKeyswitchData& driver = ctx.keyswitch_at(out.level, tile, out.sprout_bits);
        for (size_t y = 0; y < y_extent; y += tile) {
            const size_t offset = y * ctx.n() * ctx.phi();
            const GLKeyswitchPlan plan{.add_a = add_a, .tail = out.sprout_bits || fused ? &rescale : nullptr,
                                       .direct_segment_bits = out.active_sprout_segment_bits(), .output_store = output_store};
            small_keyswitch(driver, input.offset(offset), destination_b.offset(offset), destination_a.offset(offset), plan);
        }
        if (out.sprout_bits) out.mark_sprout_folded();
    }
    if (out.comp_count() == 3) out.comps.pop_back();
    if (fused) {
        if (out.sprout_bits) gl_device_commit_rational_rescale(ctx, out, rational);
        else {
            if (factor != 1) { out.scale *= factor; out.exact_scale = {}; }
            gl_device_drop_metadata(ctx, out, drops);
        }
        gl_device_compact_to_active_storage(out);
    } else if (step) {
        gl_device_rescale_inplace(ctx, out, *step);
    }
}
size_t gl_device_prepare_automorphism(GLDeviceContext& ctx, size_t level, uint8_t sprout_bits,
    GLDeviceContext::SigmaOp op, int64_t step, size_t extent) {
    (void)ctx.sigma_lut(op, step);
    return gl_device_prepare_keyswitch(ctx, level, sprout_bits, extent,
        {GLKeyswitchKind::Sigma, op, step});
}
size_t gl_device_prepare_conjugate_transpose(GLDeviceContext& ctx, size_t level, uint8_t sprout_bits) {
    (void)ctx.tau_tables();
    const size_t bytes = gl_device_prepare_keyswitch(ctx, level, sprout_bits, ctx.n(),
        {GLKeyswitchKind::ConjugateTranspose});
    return bytes + (sprout_bits ? 2 * (level + 1 + ctx.shadow_count()) * ctx.n() * ctx.n() * ctx.phi() * sizeof(int32_t)
                                : 0);
}

size_t gl_device_prepare_ctct_matmul(GLDeviceContext& ctx, size_t level, uint8_t sprout_bits) {
    (void)ctx.tau_tables();
    return std::max(
        gl_device_prepare_keyswitch(ctx, level, sprout_bits, ctx.n(), {GLKeyswitchKind::ConjugateTranspose}),
        gl_device_prepare_keyswitch(ctx, level, sprout_bits, ctx.n(), {GLKeyswitchKind::Matmul}));
}
}  // namespace cuda_gl
