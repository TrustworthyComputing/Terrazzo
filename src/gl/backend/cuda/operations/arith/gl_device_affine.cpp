#include "runtime/gl_device_require.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <vector>
#include "runtime/gl_device_array.hpp"
#include "math/modarith.hpp"
#include "math/modular/smod.cuh"
#include "math/elementwise/gl_elementwise.hpp"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_plane_ops.hpp"
#include "runtime/gl_device_batch.cuh"
#include "operations/arith/gl_device_scalar_internal.hpp"
#include "operations/core/gl_device_ciphertext_shape.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "operations/core/gl_device_operation_internal.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "math/ntt/cuda_gl_ntt_api.hpp"

namespace cuda_gl {
namespace {
constexpr size_t kMaxLeafTerms = kMaxAffineTerms;
static_assert(kMaxLeafTerms == kGlDeviceAffineChunkTerms);

bool positive_scale(long double value) { return value > 0 && std::isfinite(value); }
std::pair<long double, long double> align_scalar(long double dst, long double src,
    double scalar, long double coefficient_scale, bool integer_lift = false) {
    const long double factor = scalar_is_integer(scalar) ? 1.0L : coefficient_scale;
    if (scales_close(src, dst)) return {std::max(src, dst) * factor, factor};
    if (src < dst) return {dst, dst / src};
    if (integer_lift && scalar_is_integer(scalar)) {
        const long double ratio = std::max(1.0L, std::round(src / dst));
        if (ratio > static_cast<long double>(std::numeric_limits<uint64_t>::max()))
            throw std::invalid_argument("cuda_gl affine integer lift exceeds uint64");
        const long double output = dst * static_cast<uint64_t>(ratio);
        return {output, output / src};
    }
    return {src * factor, factor};
}
long double aligned_scale(long double scale, const GLAffineTerms& terms,
                          long double coefficient_scale) {
    for (size_t t = 0; t < terms.sources.size(); ++t)
        scale = align_scalar(scale, terms.sources[t]->scale, terms.scalars[t], coefficient_scale).first;
    return scale;
}

bool compatible(const GLDeviceContext& ctx, const GLDeviceCiphertext& ct,
                const GLDeviceCiphertext& ref, size_t level, uint8_t sprout_bits,
                size_t max_components = 2) {
    if (ct.side_limb_count || ct.comp_count() < 2 ||
        ct.comp_count() > max_components || ct.level < level || ct.level > ctx.max_level() ||
        ct.sprout_bits < sprout_bits || !positive_scale(ct.scale) || ref.comps.empty() || !ref.comps[0] ||
        (sprout_bits && (ct.sprout_limb_count < ctx.shadow_count() ||
                         ct.shadow_slots < ctx.shadow_count()))) return false;
    for (size_t c = 0; c < ct.comp_count(); ++c) {
        const auto& poly = ct.comps[c];
        if (!poly || poly->n() != ctx.n() || poly->phi() != ctx.phi() ||
            poly->plane_elems() != ref.comps[0]->plane_elems() ||
            poly->y_extent() != ref.comps[0]->y_extent() || poly->limb_count() <= level ||
            (sprout_bits && ct.shadow_slot(c, ctx.shadow_count() - 1) >= poly->limb_count())) return false;
    }
    return true;
}
bool valid_terms(const GLDeviceContext& ctx, const GLAffineTerms& terms,
                 size_t level, uint8_t sprout_bits, size_t max_components = 2,
                 size_t max_terms = kMaxLeafTerms) {
    if (terms.sources.empty() || terms.sources.size() != terms.scalars.size() ||
        terms.sources.size() > max_terms || !terms.sources.front() ||
        !std::isfinite(terms.constant)) return false;
    for (size_t t = 0; t < terms.sources.size(); ++t)
        if (!terms.sources[t] || !std::isfinite(terms.scalars[t]) ||
            !compatible(ctx, *terms.sources[t], *terms.sources.front(), level, sprout_bits, max_components))
            return false;
    return true;
}

std::vector<GLAffineCoefficients> encode_affine(GLDeviceContext& ctx,
    const GLAffineTerms& terms, size_t level, uint8_t sprout_bits, long double scale,
    const std::array<long double, kMaxLeafTerms>* factors = nullptr) {
    std::vector<GLAffineCoefficients> result(level + 1 + (sprout_bits ? ctx.shadow_count() : 0));
    for (size_t l = 0; l < result.size(); ++l) {
        const bool active = l <= level;
        const size_t table = active ? l : ctx.shadow_table_base() + l - level - 1;
        const auto& sm = ctx.tables().smod(table);
        auto& c = result[l];
        c.q = sm.q; c.q_inv = sm.q_inv; c.terms = terms.sources.size();
        const auto encode = [&](double scalar, long double factor) {
            return scalar_to_mont(ctx, table, active
                ? rounded_scaled_real_mod_q(scalar, factor, sm.q)
                : sprout_low_to_shadow(rounded_scaled_real_sprout_low(scalar, factor, sprout_bits), sprout_bits, sm.q));
        };
        c.constant = encode(terms.constant, scale);
        for (size_t t = 0; t < terms.sources.size(); ++t)
            c.scalar[t] = encode(terms.scalars[t], factors ? (*factors)[t] : scale / terms.sources[t]->scale);
    }
    return result;
}

void apply_affine(GLDeviceCiphertext& dst, const GLAffineTerms& terms, const std::vector<GLAffineCoefficients>& encoded,
    bool add, size_t components = 0) {
    std::vector<GLLinearPlane> planes;
    planes.reserve(dst.comp_count() * encoded.size() * 2);
    for_each_ciphertext_plane(dst, dst.limb_count(), dst.sprout_limb_count,
        [&](size_t c, GLCiphertextPlaneKind kind, size_t index, size_t part, int32_t* output) {
            if (components && c >= components) return;
            GLLinearPlane p{};
            p.dst = output; p.add = add;
            p.coeff = encoded[kind == GLCiphertextPlaneKind::Active ? index : dst.limb_count() + index];
            if (c != 0) p.coeff.constant = 0;
            for (size_t t = 0; t < terms.sources.size(); ++t)
                if (c < terms.sources[t]->comp_count())
                    p.src[t] = ciphertext_plane(*terms.sources[t], c, kind, index, part);
            planes.push_back(p);
        });
    launch_linear(planes, dst.comps[0]->plane_elems());
}

// Adds the terms into dst.
void finish_affine(GLDeviceContext& ctx, GLDeviceCiphertext& dst, const GLAffineTerms& terms,
                   long double scale, size_t components = 0,
                   const std::array<long double, kMaxLeafTerms>* factors = nullptr) {
    apply_affine(dst, terms, encode_affine(ctx, terms, dst.level, dst.sprout_bits, scale, factors), true, components);
}

double scalar_segment_bits(const GLDeviceCiphertext& src, double scalar,
                           long double factor, uint8_t sprout_bits) {
    const size_t bits = sprout_low_magnitude_bits(
        rounded_scaled_real_sprout_low(scalar, factor, sprout_bits), sprout_bits);
    return bits ? src.active_sprout_segment_bits() + bits : 0;
}

double affine_segment_bits(GLDeviceContext& ctx, const GLAffineTerms& terms,
                          uint8_t sprout_bits, long double scale, double bits = 0,
                          const std::array<long double, kMaxLeafTerms>* factors = nullptr) {
    for (size_t t = 0; t < terms.sources.size(); ++t) {
        const auto& src = *terms.sources[t];
        const double term_bits = scalar_segment_bits(src, terms.scalars[t],
            factors ? (*factors)[t] : scale / src.scale, sprout_bits);
        if (term_bits) bits = bits == 0 ? term_bits : gl_device_sprout_sum_segment_bits(bits, term_bits);
    }
    const size_t constant_bits = sprout_low_magnitude_bits(
        rounded_scaled_real_sprout_low(terms.constant, scale, sprout_bits), sprout_bits);
    if (constant_bits) bits = gl_device_sprout_sum_segment_bits(bits, constant_bits + 1);
    bits = std::max(bits, static_cast<double>(sprout_bits));
    gl_device_require_sprout_capacity(ctx, bits, "cuda_gl affine");
    return bits;
}

GLAffineTerms affine_chunk(const GLAffineTerms& terms, size_t base) {
    const size_t count = std::min(kMaxLeafTerms, terms.sources.size() - base);
    return {terms.sources.subspan(base, count), terms.scalars.subspan(base, count),
            base == 0 ? terms.constant : 0.0};
}

GLDeviceCiphertext allocate_affine(GLDeviceContext& ctx, const GLDeviceCiphertext& ref,
    size_t level, long double scale, uint8_t sprout_bits, size_t shadow_slots) {
    GLCiphertextMetadata metadata;
    metadata.level = level; metadata.scale = scale; metadata.sprout_bits = sprout_bits;
    metadata.shadow_slots = shadow_slots;
    metadata.sprout_limb_count = sprout_bits ? ctx.shadow_count() : 0;
    auto out = gl_device_allocate_ciphertext(ctx, metadata, 2, ref.comps[0]->y_extent());
    out.inherit_state(ref);
    return out;
}
}  // namespace

void gl_device_drop_to_level_inplace(GLDeviceCiphertext& ct, size_t level) {
    gl_device_require(!(level > ct.level),
        "cuda_gl Mod1: cannot raise a ciphertext level");
    ct.level = level;
    gl_device_compact_to_active_storage(ct);
}

void gl_device_align_sprout_bits_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, uint8_t sprout_bits) {
    if (ct.sprout_bits > sprout_bits) {
        gl_device_project_sprout_inplace(ctx, ct, sprout_bits);
    } else if (ct.sprout_bits < sprout_bits) {
        gl_device_ensure_sprout_storage(ctx, ct);
        gl_device_rescale_inplace(ctx, ct, {ct.level, sprout_bits});
    }
    gl_device_require<std::logic_error>(ct.sprout_bits == sprout_bits,
        "cuda_gl: sprout_bits alignment missed its target");
}

void gl_device_align_operand_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
    size_t level, uint8_t sprout_bits) {
    gl_device_drop_to_level_inplace(ct, level);
    gl_device_align_sprout_bits_inplace(ctx, ct, sprout_bits);
}

const GLDeviceCiphertext& gl_device_aligned_operand(GLDeviceContext& ctx,
    const GLDeviceCiphertext& src, size_t level, uint8_t sprout_bits,
    std::optional<GLDeviceCiphertext>& owned) {
    gl_device_require(src.level >= level, "cuda_gl arithmetic: operand is below the output level");
    if (src.sprout_bits >= sprout_bits) return src;
    owned.emplace(gl_device_clone(ctx, src));
    gl_device_align_operand_inplace(ctx, *owned, level, sprout_bits);
    return *owned;
}

namespace {
void append_zero_component(GLDeviceContext& ctx, GLDeviceCiphertext& ct) {
    const auto& ref = *ct.comps.front();
    ct.comps.emplace_back(std::make_unique<GLDevicePoly3D>(ctx.n(), ctx.phi(),
        ct.limb_count() + ct.shadow_slots, ref.y_extent()));
    std::vector<int32_t*> planes;
    const size_t c = ct.comp_count() - 1;
    for_each_ciphertext_plane(ct, ct.limb_count(), ct.sprout_limb_count,
        [&](size_t comp, GLCiphertextPlaneKind, size_t, size_t, int32_t* plane) { if (comp == c) planes.push_back(plane); });
    gl_device_zero_planes(planes, ref.plane_elems());
}
}  // namespace

GLDeviceCiphertext gl_device_zero_like(GLDeviceContext& ctx, const GLDeviceCiphertext& ref,
    size_t level, long double scale, uint8_t sprout_bits) {
    if (level > ctx.max_level() || !positive_scale(scale) || ref.comps.empty() || !ref.comps[0])
        throw std::invalid_argument("cuda_gl affine zero: invalid boundary");
    auto out = allocate_affine(ctx, ref, level, scale, sprout_bits,
                               sprout_bits ? std::max(ref.shadow_slots, ctx.shadow_count()) : ref.shadow_slots);
    std::vector<int32_t*> planes;
    for_each_ciphertext_plane(out, out.limb_count(), out.sprout_limb_count,
        [&](size_t, GLCiphertextPlaneKind, size_t, size_t, int32_t* p) { planes.push_back(p); });
    gl_device_zero_planes(planes, out.comps[0]->plane_elems());
    if (sprout_bits) out.mark_sprout_folded();
    return out;
}

std::optional<GLDeviceCiphertext> gl_device_try_linear_combination(
    GLDeviceContext& ctx, const GLAffineTerms& terms, size_t level,
    long double initial_scale, long double coefficient_scale,
    uint8_t sprout_bits, const GLRescaleStep* rescale) {
    // A sprout-free leaf past three terms is faster as a linear combination and a rescale (W epilogue reads).
    if (!valid_terms(ctx, terms, level, sprout_bits, 2,
                     rescale ? (sprout_bits ? kGlAffineRescaleMaxTerms : kMaxLeafTerms) : terms.sources.size()) ||
        !positive_scale(initial_scale) ||
        !positive_scale(coefficient_scale)) return std::nullopt;
    const auto& ref = *terms.sources.front();
    if (rescale && (!rescale->prescale || rescale->target_level >= level || !ref.comps[0]->is_tile() ||
        level - rescale->target_level > kGlMaxDrops || (!sprout_bits && rescale->target_sprout_bits))) return std::nullopt;
    // A sprout-free leaf folds the prescale into its encoded scalars; a grafted one scales in the rescale.
    const uint64_t prescale = rescale ? rescale->prescale : 1, scalar = sprout_bits ? prescale : 1;
    const long double scale = aligned_scale(initial_scale, terms, coefficient_scale) * (prescale / scalar);
    if (!positive_scale(scale)) return std::nullopt;
    const double bits = sprout_bits ? affine_segment_bits(ctx, terms, sprout_bits, scale) : 0;
    auto out = allocate_affine(ctx, ref, level, scale, sprout_bits, sprout_bits ? ctx.shadow_count() : 0);
    out.sprout_segment_bits = bits;
    const int64_t shift = rescale ? int64_t(sprout_bits) - rescale->target_sprout_bits : 0;
    if (rescale) (void)gl_device_validate_rescale(ctx, out, level - rescale->target_level, shift, scalar);
    const size_t limbs = out.limb_count() + out.sprout_limb_count;
    std::vector<GLAffineRescalePlane> affine(rescale ? 4 * limbs : 0);
    for (size_t base = 0; base < terms.sources.size(); base += kMaxLeafTerms) {
        const auto chunk = affine_chunk(terms, base);
        const size_t count = chunk.sources.size();
        const auto encoded = encode_affine(ctx, chunk, level, sprout_bits, scale);
        if (!rescale) apply_affine(out, chunk, encoded, base != 0);
        else for_each_ciphertext_plane(out, out.limb_count(), out.sprout_limb_count,
            [&](size_t c, GLCiphertextPlaneKind kind, size_t index, size_t part, int32_t*) {
                const size_t j = kind == GLCiphertextPlaneKind::Active ? index : out.limb_count() + index;
                auto& a = affine[(c * limbs + j) * 2 + part];
                a.terms = terms.sources.size();
                if (base == 0 && c == 0) a.constant = encoded[j].constant;
                for (size_t t = 0; t < count; ++t) {
                    a.sources[base + t] = ciphertext_plane(*chunk.sources[t], c, kind, index, part);
                    a.scalars[base + t] = encoded[j].scalar[t];
                }
            });
    }
    if (rescale) {
        const GLRationalRescale rational(ctx, out, level - rescale->target_level, shift);
        gl_device_rational_rescale(ctx, level, sprout_bits, rational.drops, rational.grow, rational.shrink,
            gl_device_keyswitch_components(out), ref.comps[0]->y_extent(), scalar, 1, nullptr, affine, bits);
        out.scale *= scalar;
        gl_device_commit_rational_rescale(ctx, out, rational);
        gl_device_compact_to_active_storage(out);
    }
    return out;
}

bool gl_device_try_tensor_affine_inplace(GLDeviceContext& ctx,
    GLDeviceCiphertext& lhs, const GLDeviceCiphertext& rhs, const GLAffineTerms& terms,
    size_t level, long double coefficient_scale) {
    const bool mixed = coefficient_scale == 0;
    const uint8_t sprout_bits = lhs.sprout_bits;
    if (&lhs == &rhs || !valid_terms(ctx, terms, level, sprout_bits, mixed ? 3 : 2) ||
        !compatible(ctx, lhs, *terms.sources.front(), level, sprout_bits) ||
        !compatible(ctx, rhs, lhs, level, sprout_bits) || lhs.level != rhs.level ||
        ((!mixed || sprout_bits) && lhs.level != level) || rhs.sprout_bits != sprout_bits ||
        lhs.sprout_limb_count != (sprout_bits ? ctx.shadow_count() : 0) ||
        rhs.sprout_limb_count != lhs.sprout_limb_count || !lhs.comps[0]->is_tile() ||
        (mixed ? terms.sources.size() != 1 : !positive_scale(coefficient_scale))) return false;
    if (sprout_bits && (lhs.shadow_slots != lhs.sprout_limb_count || rhs.shadow_slots != lhs.shadow_slots)) return false;
    for (const auto* src : terms.sources)
        if (src == &lhs || (!sprout_bits && (src->sprout_bits || src->sprout_limb_count))) return false;
    const long double product_scale = lhs.scale * rhs.scale;
    if (!positive_scale(product_scale)) return false;
    long double scale = product_scale;
    uint64_t product_factor = 1;
    std::array<long double, kMaxLeafTerms> factors{};
    if (mixed) {
        const long double add_scale = terms.sources.front()->scale;
        factors[0] = 1;
        if (scales_close(add_scale, scale)) scale = std::max(add_scale, scale);
        else if (add_scale < scale) factors[0] = integer_scalar(scale / add_scale, "affine addend alignment");
        else { product_factor = integer_scalar(add_scale / scale, "affine product alignment"); scale = add_scale; }
    } else {
        scale = aligned_scale(scale, terms, coefficient_scale);
        if (!scales_close(scale, product_scale, 0x1p-20L)) return false;
        scale = product_scale;
        for (size_t t = 0; t < terms.sources.size(); ++t) factors[t] = scale / terms.sources[t]->scale;
    }
    const bool zero_product_shadow = sprout_bits && product_factor % (uint64_t{1} << sprout_bits) == 0;
    double bits = 0;
    if (sprout_bits) {
        if (!zero_product_shadow) bits = gl_device_sprout_product_segment_bits(ctx,
            lhs.active_sprout_segment_bits(), rhs.active_sprout_segment_bits(), lhs.domain == GLDomain::EvalXW) +
            (product_factor == 1 ? 0 : std::bit_width(product_factor));
        if (!gl_device_sprout_fits(ctx, bits)) return false;
        bits = affine_segment_bits(ctx, terms, sprout_bits, scale, bits, &factors);
    }
    const auto encoded = encode_affine(ctx, terms, level, sprout_bits, scale, &factors);
    auto d2 = std::make_unique<GLDevicePoly3D>(ctx.n(), ctx.phi(), encoded.size(), lhs.comps[0]->y_extent());
    std::vector<GLTensorPlane> planes;
    planes.reserve(encoded.size() * 2);
    for (size_t l = 0; l < encoded.size(); ++l) for (size_t part = 0; part < 2; ++part) {
        const bool shadow = l > level;
        const size_t index = shadow ? l - level - 1 : l;
        const auto kind = shadow ? GLCiphertextPlaneKind::Shadow : GLCiphertextPlaneKind::Active;
        GLTensorPlane p{};
        p.coeff = encoded[l]; p.q = p.coeff.q; p.q_inv = p.coeff.q_inv;
        p.scale_product = product_factor != 1;
        if (p.scale_product) p.product = scalar_to_mont(ctx,
            shadow ? ctx.shadow_table_base() + index : index,
            shadow && zero_product_shadow ? 0 : product_factor % p.coeff.q);
        for (size_t c = 0; c < 3; ++c) {
            int32_t* dst = c == 2 ? d2->plane(l, part) : ciphertext_plane(lhs, c, kind, index, part);
            if (c == 0) p.d0 = dst;
            else if (c == 1) p.d1 = dst;
            else p.d2 = dst;
            if (c == 0) p.r0 = ciphertext_plane(rhs, c, kind, index, part);
            if (c == 1) p.r1 = ciphertext_plane(rhs, c, kind, index, part);
            for (size_t t = 0; t < terms.sources.size(); ++t)
                if (c < terms.sources[t]->comp_count())
                    p.src[c][t] = ciphertext_plane(*terms.sources[t], c, kind, index, part);
        }
        planes.push_back(p);
    }
    lhs.comps.reserve(3);
    if (mixed) gl_device_drop_to_level_inplace(lhs, level);
    const size_t count = lhs.comps[0]->plane_elems();
    launch_tensor_affine(planes, count);
    lhs.scale = scale;
    lhs.exact_scale = product_factor == 1 ? lhs.exact_scale.multiply(rhs.exact_scale) : GLExactScale{};
    lhs.sprout_segment_bits = bits;
    if (!sprout_bits) gl_device_release_detached_sprout_storage(lhs);
    lhs.comps.emplace_back(std::move(d2));
    if (sprout_bits) gl_device_compact_to_active_storage(lhs);
    return true;
}

GLDeviceCiphertext gl_device_align_affine_input(GLDeviceContext& ctx,
                              GLDeviceCiphertext ct,
                              size_t level,
                              long double scale,
                              size_t target_polys,
                              uint8_t target_sprout_bits) {
    const bool sprout_bits_move = ct.sprout_bits != target_sprout_bits;
    gl_device_align_operand_inplace(ctx, ct, level, target_sprout_bits);
    if (!sprout_bits_move) ct.scale = scale;
    gl_device_require(!(target_polys < ct.comp_count()),
        "cuda_gl Mod1: cannot shrink degree by padding");
    while (ct.comp_count() < target_polys) {
        append_zero_component(ctx, ct);
    }
    return ct;
}

void scale_up_to_match(GLDeviceContext& ctx,
                       GLDeviceCiphertext& ct,
                       long double target_scale) {
    if (scales_close(ct.scale, target_scale)) {
        ct.scale = target_scale;
        return;
    }
    gl_device_require(!(ct.scale > target_scale),
        "cuda_gl Mod1: cannot scale down for addition");
    const long double ratio = target_scale / ct.scale;
    const uint64_t scalar =
        integer_scalar(ratio, "cuda_gl Mod1 scale alignment");
    gl_device_multiply_integer_scalar_eval_xw_inplace(
        ctx, ct, scalar, target_scale);
}

void gl_device_add_aligned(GLDeviceContext& ctx, GLDeviceCiphertext& dst, const GLDeviceCiphertext& src) {
    const double scalar = 1.0;
    const size_t level = std::min(src.level, dst.level);
    const size_t polys = std::max(src.comp_count(), dst.comp_count());
    const uint8_t target_sprout_bits = src.level < dst.level ? src.sprout_bits : dst.sprout_bits;
    const long double dst_scale = dst.scale;
    dst = gl_device_align_affine_input(ctx, std::move(dst), level, dst_scale, polys,
                        target_sprout_bits);

    std::optional<GLDeviceCiphertext> aligned_src;
    const auto& aligned = gl_device_aligned_operand(ctx, src, level, target_sprout_bits, aligned_src);

    const auto [output_scale, scalar_scale] = align_scalar(
        dst.scale, aligned.scale, scalar, static_cast<long double>(ctx.q_moduli()[level]), true);
    if (scales_close(aligned.scale, dst.scale)) dst.scale = std::max(aligned.scale, dst.scale);
    scale_up_to_match(ctx, dst, output_scale);
    gl_device_require<std::runtime_error>(scales_close(aligned.scale * scalar_scale, dst.scale),
        "cuda_gl Mod1 scalar-MAC scale mismatch");
    double result_segment_bits = dst.active_sprout_segment_bits();
    if (dst.sprout_limb_count != 0) {
        const double term_bits = scalar_segment_bits(aligned, scalar, scalar_scale, target_sprout_bits);
        if (term_bits) {
            result_segment_bits = gl_device_prepare_sprout(ctx, dst, [&](double bits) {
                return gl_device_sprout_sum_segment_bits(bits, term_bits);
            }, "cuda_gl Mod1 scalar FMA");
        }
    }
    const std::array sources{&aligned};
    const std::array scalars{scalar};
    const GLAffineTerms terms{sources, scalars};
    std::array<long double, kMaxLeafTerms> factors{scalar_scale};
    finish_affine(ctx, dst, terms, dst.scale, aligned.comp_count(), &factors);
    if (dst.sprout_limb_count != 0) dst.sprout_segment_bits = result_segment_bits;
}

void gl_device_add_real_constant_eval_xw_inplace(GLDeviceContext& ctx,
    GLDeviceCiphertext& ct, double constant, long double scalar_scale) {
    if (constant == 0) return;
    if (ct.comp_count() < 2) throw std::invalid_argument("cuda_gl affine constant: missing component");
    const GLAffineTerms terms{{}, {}, constant};
    const double bits = ct.sprout_bits ? affine_segment_bits(ctx, terms, ct.sprout_bits, scalar_scale,
        ct.active_sprout_segment_bits()) : 0;
    finish_affine(ctx, ct, terms, scalar_scale, 1);
    if (ct.sprout_bits) ct.sprout_segment_bits = bits;
}

void gl_device_multiply_integer_scalar_eval_xw_inplace(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& ct,
    uint64_t scalar,
    long double output_scale) {
    gl_device_require(scalar != 0,
        "cuda_gl Mod1 integer scalar must be positive");
    if (scalar == 1) {
        ct.scale = output_scale;
        return;
    }
    const bool live_sprout = ct.sprout_limb_count != 0 && ct.sprout_bits != 0;
    const size_t count = ct.comps[0]->plane_elems();
    std::vector<GLLinearPlane> planes;
    planes.reserve(ct.comp_count() *
                   (ct.limb_count() + ct.side_limb_count +
                    (live_sprout ? ct.sprout_limb_count : 0)) *
                   GLDevicePoly3D::kPartCount);
    std::vector<int32_t*> zero_planes;
    const auto append = [&](int32_t* dst, size_t limb) {
        const auto& sm = ctx.tables().smod(limb);
        const auto mont = scalar_to_mont(ctx, limb, scalar % static_cast<uint64_t>(sm.q));
        planes.push_back(gl_linear_plane(dst, dst, mont, sm, false));
    };
    bool modular_sprout_relift = false;
    bool kills_sprout = false;
    double required_segment_bits = ct.active_sprout_segment_bits();
    for_each_ciphertext_plane(ct, ct.limb_count(), 0,
        [&](size_t, GLCiphertextPlaneKind, size_t limb, size_t, int32_t* plane) {
            append(plane, limb);
        });
    for (size_t j = 0; j < ct.side_limb_count; ++j)
        for (auto& comp : ct.comps)
            for (size_t part = 0; part < GLDevicePoly3D::kPartCount; ++part)
                append(comp->plane(ct.side_slot(j), part), ctx.side_table_base() + j);
    if (live_sprout) {
        const size_t sprout_bits = ct.sprout_bits;
        const uint64_t sprout_modulus = uint64_t{1} << sprout_bits;
        kills_sprout = (scalar % sprout_modulus) == 0;
        if (!kills_sprout) {
            required_segment_bits += std::bit_width(scalar - 1);
            if (!gl_device_sprout_fits(ctx, required_segment_bits)) {
                gl_device_require(ct.side_limb_count == 0, "integer scalar modular relift: ModRaise side limbs are live");
                modular_sprout_relift = true;
            }
        }
        for_each_ciphertext_plane(ct, 0, ct.sprout_limb_count,
            [&](size_t, GLCiphertextPlaneKind, size_t j, size_t, int32_t* plane) {
                if (kills_sprout) zero_planes.push_back(plane);
                else if (!modular_sprout_relift) append(plane, ctx.shadow_table_base() + j);
            });
    }
    launch_linear(planes, count, false);
    gl_device_zero_planes(zero_planes, count);
    if (modular_sprout_relift) {
        gl_device_fold_shadows(ctx, ct.level, ct.sprout_bits, ct.active_sprout_segment_bits(),
            gl_device_keyswitch_components(ct), ct.comps[0]->y_extent(), scalar);
    }
    if (live_sprout) {
        if (kills_sprout || modular_sprout_relift) {
            ct.mark_sprout_folded();
        } else {
            ct.sprout_segment_bits = required_segment_bits;
        }
    }
    ct.scale = output_scale;
    ct.exact_scale = GLExactScale{};
}

void gl_device_mul_i_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct) {
    gl_device_require(ct.side_limb_count == 0, "gl_device_mul_i_inplace: ModRaise side limbs are live");
    std::vector<GLLinearPlane> planes;
    for_each_ciphertext_plane(ct, ct.limb_count(), ct.sprout_limb_count,
        [&](size_t, GLCiphertextPlaneKind kind, size_t index, size_t part, int32_t* plane) {
            const size_t table_limb = gl_device_table_limb(ctx, kind, index);
            planes.push_back(gl_linear_plane(plane, plane, gl_device_dual_real_i_mont(ctx, table_limb, part, false),
                                             ctx.tables().smod(table_limb), false));
        });
    launch_linear(planes, ct.comps[0]->plane_elems(), false);
}

}  // namespace cuda_gl
