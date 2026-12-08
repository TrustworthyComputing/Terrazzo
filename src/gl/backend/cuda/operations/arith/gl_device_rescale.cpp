#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "operations/core/gl_device_operation_internal.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "operations/arith/gl_device_transform_internal.hpp"
#include "runtime/gl_device_plane_ops.hpp"
#include "math/elementwise/gl_elementwise.hpp"

namespace cuda_gl {
namespace {

void scale_pow2(const std::vector<GLPlaneRef>& planes,
                const GLNTTTables& tables,
                size_t elems,
                size_t bits) {
    std::vector<GLLinearPlane> batch;
    for (const GLPlaneRef& plane : planes) {
        const uint64_t q = tables.modulus(plane.limb);
        batch.push_back(gl_linear_plane(plane.ptr, plane.ptr,
            gl_host_to_mont_centered((uint64_t{1} << bits) % q, tables.host_mont(plane.limb)),
            tables.smod(plane.limb), false));
    }
    launch_linear(batch, elems, false);
}

}  // namespace

void gl_device_eval_y(GLDeviceContext& ctx, GLDeviceCiphertext& dst,
                      const GLDeviceCiphertext& src, bool inverse) {
    const size_t limbs = src.limb_count();
    gl_device_require((src.sprout_bits == 0) == (src.sprout_limb_count == 0),
        "Eval-Y bridge: inconsistent sprout metadata");
    gl_device_require(dst.comp_count() == src.comp_count() && dst.limb_count() == limbs &&
        dst.shadow_slots >= src.sprout_limb_count, "Eval-Y bridge: output shape mismatch");
    for (size_t c = 0; c < src.comp_count(); ++c)
        gl_device_require(src.comps[c] && dst.comps[c] && src.comps[c]->limb_count() >= limbs &&
            dst.comps[c]->limb_count() >= limbs, "Eval-Y bridge: a null or short component");
    GLNTTLaunch launch{.dir = inverse ? GLNTTDirection::kInverse : GLNTTDirection::kForward};
    for (size_t c = 0; c < src.comp_count(); ++c) {
        const auto slots = gl_device_component_slots(ctx, src, c);
        gl_device_append_ntt_planes(launch, *dst.comps[c], gl_device_component_slots(ctx, dst, c), src.comps[c].get(), &slots);
    }
    gl_device_ntt(launch, ctx.tables(), GLAxis::Y, ctx.n());

    if (src.state_known)
        dst.set_state(static_cast<GLDomain>((static_cast<uint8_t>(src.domain) & 3) | (inverse ? 0 : 4)),
                      src.message_state);
}

void gl_device_eval_y_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, bool inverse) {
    gl_device_eval_y(ctx, ct, ct, inverse);
}

void gl_device_canonicalize_sprout_eval_xw_inplace(GLDeviceContext& ctx, std::span<GLDeviceCiphertext* const> cts) {
    std::vector<GLDeviceCiphertext*> folded, rest;
    std::vector<GLKeyswitchComponent> components;
    for (GLDeviceCiphertext* ct : cts) {
        gl_device_require_state(*ct, GLDomain::EvalXW, ct->message_state, "sprout canonicalization");
        gl_device_require(ct->comp_count() != 0 && ct->side_limb_count == 0,
                "sprout canonicalization requires active Q components");
        if (ct->sprout_limb_count == 0 || ct->sprout_bits == 0) continue;
        gl_device_require(ct->sprout_limb_count == ctx.shadow_count() && ct->shadow_slots >= ct->sprout_limb_count,
                "sprout canonicalization has malformed sprout storage");
        gl_device_require_sprout_capacity(ctx, ct->active_sprout_segment_bits(), "sprout canonicalization");
        if (ct->active_sprout_segment_bits() <= static_cast<double>(ct->sprout_bits)) continue;
        const GLDeviceCiphertext* first = folded.empty() ? ct : folded.front();
        if (ct->level != first->level || ct->sprout_bits != first->sprout_bits ||
            ct->active_sprout_segment_bits() != first->active_sprout_segment_bits() ||
            ct->comps.front()->y_extent() != first->comps.front()->y_extent()) {
            rest.push_back(ct);
            continue;
        }
        folded.push_back(ct);
        for (size_t component = 0; component < ct->comp_count(); ++component)
            components.push_back(gl_device_keyswitch_component(*ct, component));
    }
    if (folded.empty()) return;
    const GLDeviceCiphertext& first = *folded.front();
    gl_device_fold_shadows(ctx, first.level, first.sprout_bits, first.active_sprout_segment_bits(), components,
                          first.comps.front()->y_extent());
    for (GLDeviceCiphertext* ct : folded) ct->mark_sprout_folded();
    if (!rest.empty()) gl_device_canonicalize_sprout_eval_xw_inplace(ctx, rest);
}

void gl_device_canonicalize_sprout_eval_xw_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct) {
    GLDeviceCiphertext* const one[] = {&ct};
    gl_device_canonicalize_sprout_eval_xw_inplace(ctx, one);
}

namespace {

void grow_sprout(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
                 size_t c) {
    if (c == 0) return;
    const size_t elems = ct.comps[0]->plane_elems();
    const double grow_segment_bits =
        ct.active_sprout_segment_bits() + static_cast<double>(c);
    gl_device_require_sprout_capacity(
        ctx, grow_segment_bits, "grafted Inv-RS grow");
    if (ct.sprout_limb_count == 0) {
        gl_device_require(ct.side_limb_count == 0,
                "graft rescale: cannot resurrect sprouts before ModRaise "
                "side limbs are consumed");
        gl_device_ensure_sprout_storage(ctx, ct);
        gl_device_require(ct.shadow_base_slot > 0,
                "graft rescale: sprout attachment failed");
        ct.sprout_limb_count = ctx.shadow_count();
        ct.sprout_bits = 0;
        gl_device_zero_planes(ciphertext_planes(ct, 0, ct.sprout_limb_count), elems);
    }
    gl_device_require(ct.sprout_bits + c <=
                ctx.params().getSproutConfig().top_sprout_bits,
            "graft rescale: sprout_bits + c exceeds top_sprout_bits");
    std::vector<GLPlaneRef> pow2_planes;
    pow2_planes.reserve(ct.comp_count() * 2 *
                        (ct.limb_count() + ct.sprout_limb_count));
    for_each_ciphertext_plane(ct, ct.limb_count(), ct.sprout_limb_count,
        [&](size_t, GLCiphertextPlaneKind kind, size_t index, size_t part, int32_t* plane) {
            pow2_planes.push_back({plane, gl_device_table_limb(ctx, kind, index), static_cast<uint32_t>(part)});
        });
    scale_pow2(pow2_planes, ctx.tables(), elems, c);
    gl_device_grow_sprout_metadata(ct, c);
    ct.sprout_segment_bits = grow_segment_bits;
}

void rational_rescale_eval_xw(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
                         const GLRationalRescale& rational,
                         uint64_t input_scalar_a, uint64_t input_scalar_b,
                         size_t extent) {
    if (!ct.sprout_bits && rational.grow) {
        gl_device_ensure_sprout_storage(ctx, ct);
        ct.sprout_limb_count = ctx.shadow_count();
    }
    gl_device_rational_rescale(ctx, ct.level, ct.sprout_bits, rational.drops, rational.grow,
                        rational.shrink, gl_device_keyswitch_components(ct), extent, input_scalar_a, input_scalar_b,
                        nullptr, {}, ct.active_sprout_segment_bits());

    if (input_scalar_a != 1 || input_scalar_b != 1) {
        ct.scale *= static_cast<long double>(input_scalar_a) *
                    static_cast<long double>(input_scalar_b);
        ct.exact_scale = GLExactScale{};
    }
    gl_device_commit_rational_rescale(ctx, ct, rational);
}

void shrink_sprout_eval_xw(GLDeviceContext& ctx, GLDeviceCiphertext& ct, size_t b,
                  size_t extent) {
    if (b != 0) {
        gl_device_require(ct.sprout_limb_count > 0,
                "graft rescale: shift needs an active sprout");
        gl_device_require(b <= ct.sprout_bits, "graft rescale: shift exceeds sprout_bits");
        gl_device_rational_rescale(ctx, ct.level, ct.sprout_bits, 0, 0, b, gl_device_keyswitch_components(ct), extent,
            1, 1, nullptr, {}, ct.active_sprout_segment_bits());
        gl_device_shrink_sprout_metadata(ct, b);
        ct.mark_sprout_folded();
    }
}

}  // namespace

void gl_device_rescale_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLRescaleStep& step,
                               uint64_t scalar) {
    gl_device_require(step.target_level <= ct.level && step.prescale && scalar, "rescale: invalid boundary");
    const size_t drops = ct.level - step.target_level;
    const int64_t shift = int64_t(ct.sprout_bits) - step.target_sprout_bits;
    auto rational = gl_device_validate_rescale(ctx, ct, drops, shift, scalar, step.prescale);
    gl_device_require((scalar == 1 && step.prescale == 1) || drops > 0, "scaled rescale requires a drop");
    gl_device_require(ct.comp_count() == 2 || ct.comp_count() == 3, "rescale has an invalid component count");
    if (ct.comp_count() == 2 && shift >= 0 && drops && (scalar > 1 || step.prescale > 1)) {
        // An exact scalar / Q / 2^shift cancels on the surviving Q residues: only the sprout projection remains.
        __uint128_t factor = static_cast<__uint128_t>(scalar) * step.prescale;
        for (size_t level = ct.level; level > step.target_level && factor; --level) {
            const uint64_t q = ctx.tables().modulus(level);
            factor = factor % q ? 0 : factor / q;
        }
        if (factor == (uint64_t{1} << shift)) {
            ct.scale *= static_cast<long double>(scalar) * step.prescale;
            ct.exact_scale = GLExactScale{};
            gl_device_drop_metadata(ctx, ct, drops);
            ct.scale = std::ldexp(ct.scale, -static_cast<int>(shift));
            gl_device_project_sprout_inplace(ctx, ct, step.target_sprout_bits);
            // Shadows stay valid modulo the smaller sprout; the consuming rescale or keyswitch folds them.
            gl_device_compact_to_active_storage(ct);
            return;
        }
    }
    // The rescale runs in EvalXW: EvalXYW brackets with the Y transform, EvalW with the X transform.
    const GLDomain domain = ct.state_known ? ct.domain : GLDomain::EvalXW;
    const bool bracket = domain != GLDomain::EvalXW && (drops || rational.shrink);
    const auto move = [&](bool in) {
        if (domain == GLDomain::EvalXYW) return gl_device_eval_y_inplace(ctx, ct, in);
        gl_device_require(domain == GLDomain::EvalW, "rescale: unsupported input domain");
        gl_device_transform_poly(ctx, ct, GLAxis::X, in ? GLNTTDirection::kForward : GLNTTDirection::kInverse);
        ct.set_state(in ? GLDomain::EvalXW : GLDomain::EvalW, ct.message_state);
    };
    if (bracket) move(true);
    const size_t extent = ct.comps[0]->y_extent();
    if (drops == 0) {
        grow_sprout(ctx, ct, rational.grow);
        shrink_sprout_eval_xw(ctx, ct, rational.shrink, extent);
    }
    // Passes of at most two drops: the first carries the grow and the scalars, the last the shrink.
    for (size_t done = 0; done < drops;) {
        const size_t pass = std::min(drops - done, kGlMaxDrops);
        GLRationalRescale part = rational;
        part.drops = pass;
        if (done) part.grow = 0;
        if (done + pass < drops) part.shrink = 0;
        rational_rescale_eval_xw(ctx, ct, part, done ? 1 : scalar, done ? 1 : step.prescale, extent);
        done += pass;
    }
    if (bracket) move(false);
    if (ct.side_limb_count == 0 && !ct.comps.empty()) gl_device_compact_to_active_storage(ct);
    gl_device_require<std::logic_error>(ct.level == step.target_level && ct.sprout_bits == step.target_sprout_bits,
        "rescale missed its boundary");
}

void gl_device_prepare_square_rescale(GLDeviceContext& ctx, GLDeviceCiphertext& ct, long double logical) {
    gl_device_require((ct.scale > 0.0L) && (logical > 0.0L),
        "cuda_gl Mod1 square preconditioner: invalid scale");
    const long double log_ratio = std::log2(ct.scale / logical);
    const long long representation_bits = std::llround(log_ratio);
    gl_device_require<std::logic_error>(!(std::abs(log_ratio - static_cast<long double>(representation_bits)) > 0x1p-20L),
        "cuda_gl Mod1 square preconditioner: the physical/logical ratio is not a power of two");
    gl_device_require<std::logic_error>(!(representation_bits < 0),
        "cuda_gl Mod1 square preconditioner: physical scale is below the logical scale");
    if (representation_bits == 0) return;

    const size_t shrink = static_cast<size_t>(2 * representation_bits);
    gl_device_require<std::logic_error>(!(shrink > ct.sprout_bits),
        "cuda_gl Mod1 K1 square preconditioner exceeds sprout_bits");
    gl_device_rescale_inplace(ctx, ct, {ct.level, static_cast<uint8_t>(ct.sprout_bits - shrink)});
}

void gl_device_project_sprout_inplace(GLDeviceContext& ctx,
                                         GLDeviceCiphertext& ct,
                                         uint8_t target_sprout_bits) {
    gl_device_require(ct.side_limb_count == 0,
            "graft projection: ModRaise side limbs are live");
    gl_device_require(target_sprout_bits <= ct.sprout_bits,
            "graft projection: target does not divide the live sprout");
    if (target_sprout_bits == ct.sprout_bits) return;
    if (target_sprout_bits == 0) {
        ct.sprout_limb_count = 0;
        ct.sprout_bits = 0;
        ct.mark_sprout_folded();
        gl_device_release_detached_sprout_storage(ct);
        return;
    }
    gl_device_require(ct.sprout_limb_count == ctx.shadow_count(),
            "graft projection: malformed shadow sprout set");
    // The shadows stay congruent modulo the smaller sprout.
    ct.sprout_bits = target_sprout_bits;
}

void gl_device_lift_sprout_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct) {
    const uint64_t q = ctx.tables().modulus(ct.level + 1);
    gl_device_multiply_integer_scalar_eval_xw_inplace(ctx, ct, q, ct.scale * static_cast<long double>(q));
    gl_device_canonicalize_sprout_eval_xw_inplace(ctx, ct);
    // The new limb is c q = 0 before the shrink, which reads the shadows.
    const size_t limbs = ct.limb_count(), elems = ct.comps[0]->plane_elems();
    std::vector<int32_t*> zero;
    for (auto& comp : ct.comps) {
        comp->compact_keeping_tail(limbs, ct.shadow_slots);
        comp->append_limb_count(limbs + 1 + ct.shadow_slots, limbs);
        for (size_t part = 0; part < GLDevicePoly3D::kPartCount; ++part) zero.push_back(comp->plane(limbs, part));
    }
    gl_device_zero_planes(zero, elems);
    ++ct.level;
    ct.shadow_base_slot = ct.limb_count();
    gl_device_rescale_inplace(ctx, ct, {ct.level});
}

}  // namespace cuda_gl
