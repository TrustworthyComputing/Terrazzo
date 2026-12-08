#include "operations/keyswitch/gl_keyswitch_state.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "runtime/gl_device_require.hpp"
#include "gl/context/gl_context.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_ciphertext_shape.hpp"
#include "operations/core/gl_device_y_tile.hpp"
#include "operations/core/gl_device_operation_internal.hpp"
#include "operations/arith/gl_device_scalar_internal.hpp"

namespace cuda_gl {

namespace {

inline void append_product_planes(GLKeyswitchProduct& p, const GLDeviceCiphertext& lhs,
    const GLDeviceCiphertext& rhs, const GLDeviceCiphertext* correction,
    size_t index, bool shadow = false, const GLDeviceCiphertext* source = nullptr) {
    for (size_t c = 0; c < 2; ++c) {
        const auto append = [&](auto& planes, const GLDeviceCiphertext& ct) {
            const size_t limb = shadow ? ct.shadow_slot(c, index) : index;
            planes.push_back(ct.comps[c]->plane(limb, 0), ct.comps[c]->plane(limb, 1));
        };
        append(p.out[c], lhs);
        append(p.lhs[c], source ? *source : lhs);
        append(p.rhs[c], rhs);
        if (correction) append(p.correction[c], *correction);
    }
}

bool product_rescale_boundary(
    GLDeviceContext& ctx, const GLDeviceCiphertext& input,
    const GLRescaleStep& step) {
    if (!gl_device_storage_ok(ctx, input) || step.target_level >= input.level ||
        step.prescale == 0) return false;
    if (step.target_sprout_bits > ctx.host().params.getSproutConfig().top_sprout_bits) return false;
    // A plain product rescales any drops after its tail; a grafted one fuses them all.
    const size_t drops = input.level - step.target_level;
    if (input.sprout_bits == 0) return true;
    return drops <= kGlMaxDrops &&
        drops <= ctx.keyswitch_at(
            input.level, input.comps[0]->y_extent() == ctx.n() ? 2 : input.comps[0]->y_extent(),
            input.sprout_bits).prepared->drop_tables.size();
}

void validate_product(GLDeviceContext& ctx, const GLDeviceCiphertext& lhs, const GLDeviceCiphertext& rhs,
                      const GLRescaleStep& step,
                      const GLProductAffine& affine, const GLDeviceCiphertext* source) {
    gl_device_require(product_rescale_boundary(ctx, lhs, step),
        "affine product: unsupported output geometry or rescale boundary");
    gl_device_require(affine.factor >= 1 && affine.factor <= 2 && std::isfinite(affine.constant),
        "affine product: invalid factor or constant");
    gl_device_require(affine.addend == nullptr || affine.addend_scale_ratio > 0,
        "affine product: zero addend scale ratio");
    const size_t extent = lhs.comps[0]->y_extent();
    if (affine.addend != nullptr) {
        gl_device_require(gl_device_storage_ok(ctx, *affine.addend) && affine.addend->comps[0]->y_extent() == extent,
            "affine product: addend extent mismatch");
    }
    for (const auto* input : {&lhs, &rhs, affine.addend, source}) {
        if (input == nullptr) continue;
        gl_device_require(gl_device_storage_ok(ctx, *input),
            "affine product: malformed operand");
        const size_t input_extent = input->comps[0]->y_extent();
        gl_device_require(input_extent == extent || (input == &rhs && input != source && input_extent == 1),
            "affine product: extent mismatch");
        gl_device_require(input->level >= lhs.level && (lhs.sprout_bits == 0 ||
            (input->sprout_bits >= lhs.sprout_bits && input->sprout_limb_count == lhs.sprout_limb_count)),
            "affine product: incompatible operand boundary");
        gl_device_require(std::isfinite(input->scale) && input->scale > 0.0L,
            "affine product: invalid operand scale");
        gl_device_require_state(*input, GLDomain::EvalXW, input->message_state, "affine product");
        gl_device_require(!lhs.state_known || !input->state_known || input->message_state == lhs.message_state,
            "affine product: message encoding mismatch");
    }
    gl_device_require_state(lhs, GLDomain::EvalXW, lhs.message_state, "affine product output");
}

void run_product(GLDeviceContext& ctx, GLDeviceCiphertext& lhs,
                 const GLDeviceCiphertext& rhs, bool square,
                 const GLRescaleStep& step,
                 const GLProductAffine& affine, const GLDeviceCiphertext* source = nullptr) {
    const GLDeviceCiphertext& in = source ? *source : lhs;
    const auto* correction = affine.addend;
    const double constant = affine.constant;
    const GLRationalRescale rational(ctx, lhs, lhs.level - step.target_level,
        static_cast<int64_t>(lhs.sprout_bits) - step.target_sprout_bits);
    const long double raw_product_scale = in.scale * rhs.scale;
    gl_device_require(std::isfinite(raw_product_scale) && raw_product_scale > 0.0L,
        "affine product: invalid physical product scale");
    long double affine_scale = raw_product_scale;
    if (correction != nullptr) {
        const long double correction_scale = correction->scale * affine.addend_scale_ratio;
        gl_device_require(std::isfinite(correction_scale) && correction_scale > 0.0L,
            "affine product: correction scale overflow");
        if (!scales_close(affine_scale, correction_scale))
            affine_scale = std::max(affine_scale, correction_scale);
    }
    gl_device_require(std::isfinite(affine_scale * step.prescale),
        "affine product: prescaled output scale overflow");
    const GLExactScale product_exact =
        affine.factor == 1 && correction == nullptr && constant == 0.0 && step.prescale == 1
        ? in.exact_scale.multiply(rhs.exact_scale) : GLExactScale{};
    GLKeyswitchData& driver = ctx.keyswitch_at(lhs.level, lhs.comps[0]->y_extent(), lhs.sprout_bits);
    GLScratch operation_memory(ctx.scratch(), driver.scratch_bytes);
    GLKeyswitchProduct product;
    product.square = square;
    product.rhs_y_extent = rhs.comps[0]->y_extent();
    const auto prescaled_alignment = [&](long double ratio, const char* who) {
        const long double value = ratio * static_cast<long double>(step.prescale);
        if (!std::isfinite(value) || value < 0.5L ||
            value > static_cast<long double>(std::numeric_limits<uint64_t>::max()))
            throw std::invalid_argument(std::string(who) + " is not representable");
        return static_cast<uint64_t>(std::round(value));
    };
    const uint64_t product_align = prescaled_alignment(affine_scale / raw_product_scale, "cuda_gl product alignment");
    const uint64_t correction_align = correction == nullptr ? uint64_t{0}
        : prescaled_alignment(affine_scale / correction->scale, "cuda_gl product correction alignment");
    const auto mul_mod = [](uint64_t a, uint64_t b, uint64_t mod) { return (a % mod) * (b % mod) % mod; };
    // The factor, the addend and the constant join before the tail, prescaled, on every Q limb.
    for (size_t j = 0; j < lhs.limb_count(); ++j) {
        append_product_planes(product, lhs, rhs, correction, j, false, source);
        const uint64_t q = ctx.tables().modulus(j);
        product.factor_mont.push_back(scalar_to_mont(ctx, j, mul_mod(affine.factor, product_align, q)));
        if (correction != nullptr) {
            const uint64_t magnitude = correction_align % q;
            product.correction_mont.push_back(scalar_to_mont(ctx, j, magnitude ? q - magnitude : 0));
        }
        product.constant_mont.push_back(scalar_to_mont(ctx, j,
            mul_mod(rounded_scaled_real_mod_q(constant, affine_scale, q), step.prescale, q)));
    }
    // A plain product past the ModDown's drops, or with its ModDown before the drop, rescales after the tail.
    const bool fuse = lhs.sprout_bits ||
        (!step.moddown_before_drop && rational.drops <= driver.prepared->drop_tables.size());
    const GLRationalRescale tail = fuse ? rational : GLRationalRescale(ctx, lhs, 0, 0, 0);
    if (lhs.sprout_bits) {
        const size_t sprout_bits = lhs.sprout_bits;
        const uint64_t sprout_mask = (uint64_t{1} << sprout_bits) - 1;
        const auto mul_sprout = [sprout_mask](uint64_t a, uint64_t b) {
            return ((a & sprout_mask) * (b & sprout_mask)) & sprout_mask;
        };
        const uint64_t factor_low = mul_sprout(affine.factor, product_align);
        const uint64_t correction_low = correction ? (uint64_t{0} - correction_align) & sprout_mask : 0;
        const uint64_t constant_low = mul_sprout(rounded_scaled_real_sprout_low(constant, affine_scale, sprout_bits),
                                                 step.prescale);
        bool has_segment_term = false;
        double affine_segment_bits = 0.0, tile_affine_segment_bits = 0.0;
        const auto include_segment_term = [&](double bits, bool product_term = false) {
            const double tile_bits = product_term ? bits - std::log2(ctx.n()) : bits;
            if (!has_segment_term) {
                affine_segment_bits = bits;
                tile_affine_segment_bits = tile_bits;
                has_segment_term = true;
            } else {
                affine_segment_bits = gl_device_sprout_sum_segment_bits(affine_segment_bits, bits);
                tile_affine_segment_bits = gl_device_sprout_sum_segment_bits(tile_affine_segment_bits, tile_bits);
            }
        };
        const size_t factor_bits = sprout_low_magnitude_bits(factor_low, sprout_bits);
        const double source_segment_bits = factor_bits == 0 ? 0.0 :
            gl_device_sprout_product_segment_bits(ctx, in.active_sprout_segment_bits(),
                rhs.active_sprout_segment_bits()) + (factor_low == 1 ? 0 : factor_bits);
        product.sprout_source_segment_bits = factor_bits == 0 ? 0.0 : source_segment_bits - std::log2(ctx.n());
        if (factor_bits != 0) include_segment_term(source_segment_bits, true);
        if (correction != nullptr) {
            const size_t correction_bits = sprout_low_magnitude_bits(correction_low, sprout_bits);
            if (correction_bits != 0)
                include_segment_term(correction->active_sprout_segment_bits() + correction_bits);
        }
        const size_t constant_bits = sprout_low_magnitude_bits(constant_low, sprout_bits);
        if (constant_bits != 0) include_segment_term(static_cast<double>(constant_bits));
        // Tile products act on each Y slice alone: at most 4 n p scalar products per lane.
        product.sprout_direct_segment_bits = has_segment_term ? tile_affine_segment_bits + 1.0 : 0.0;
        if (has_segment_term)
            gl_device_require_sprout_capacity(ctx, affine_segment_bits + static_cast<double>(rational.grow),
                "cuda_gl product fused graft product");
        for (size_t j = 0; j < lhs.sprout_limb_count; ++j) {
            append_product_planes(product, lhs, rhs, correction, j, true, source);
            const size_t limb = ctx.shadow_table_base() + j;
            const uint64_t q = ctx.tables().modulus(limb);
            product.factor_mont.push_back(scalar_to_mont(ctx, limb, sprout_low_to_shadow(factor_low, sprout_bits, q)));
            if (correction != nullptr)
                product.correction_mont.push_back(scalar_to_mont(ctx, limb,
                    sprout_low_to_shadow(correction_low, sprout_bits, q)));
            product.constant_mont.push_back(scalar_to_mont(ctx, limb,
                sprout_low_to_shadow(constant_low, sprout_bits, q)));
        }
    } else if (tail.grow) {
        // A sprout-free product growing a sprout writes its output shadows in the tail.
        gl_device_ensure_sprout_storage(ctx, lhs);
        lhs.sprout_limb_count = ctx.shadow_count();
        for (size_t j = 0; j < lhs.sprout_limb_count; ++j)
            for (size_t c = 0; c < 2; ++c)
                product.out[c].push_back(lhs.comps[c]->plane(lhs.shadow_slot(c, j), 0),
                                         lhs.comps[c]->plane(lhs.shadow_slot(c, j), 1));
    }
    const GLSproutKey* relin = lhs.sprout_bits ? &ctx.sprout_relin_key(lhs.level, lhs.sprout_bits) : nullptr;
    const GLKeyswitchRescaleTail rescale{tail.drops, 1, tail.grow, tail.shrink};
    const size_t qc = lhs.limb_count();
    small_keyswitch(driver, {product.lhs[1], {}, relin ? relin->key : &ctx.relin_key(lhs.level), relin},
        product_output(product, 0, qc), product_output(product, 1, qc), {.add_a = true, .tail = &rescale,
        .product = &product, .bridge = !relin && tail.grow ? &ctx.rescale_tables_at(lhs.level) : nullptr});
    lhs.scale = affine_scale * static_cast<long double>(step.prescale);
    lhs.exact_scale = product_exact;
    gl_device_commit_rational_rescale(ctx, lhs, tail);
    if (!fuse) gl_device_rescale_inplace(ctx, lhs, {step.target_level, step.target_sprout_bits});
    gl_device_require<std::logic_error>(lhs.level == step.target_level && lhs.sprout_bits == step.target_sprout_bits,
        "cuda_gl product missed its rescale target");
}

}  // namespace

namespace {

void run_full_product(GLDeviceContext& ctx, GLDeviceCiphertext& lhs, const GLDeviceCiphertext& rhs, bool square,
    const GLRescaleStep& step, const GLProductAffine& affine, const GLDeviceCiphertext* source) {
    gl_device_require(affine.addend == nullptr, "affine product: full planes take no addend");
    if (step.target_sprout_bits) gl_device_ensure_sprout_storage(ctx, lhs);
    const bool full_rhs = !square && rhs.comps[0]->y_extent() == ctx.n();
    const size_t k = ctx.desc().product_tile_extent;
    GLScratch memory(ctx.scratch(), ctx.keyswitch_at(lhs.level, k, lhs.sprout_bits).scratch_bytes);
    GLCiphertextMetadata output;
    for (size_t y = 0; y < ctx.n(); y += k) {
        GLDeviceCiphertext tile = gl_device_y_tile_view(lhs, y, k);
        std::optional<GLDeviceCiphertext> source_tile, rhs_tile;
        if (source) source_tile.emplace(gl_device_y_tile_view(*source, y, k));
        if (full_rhs) rhs_tile.emplace(gl_device_y_tile_view(rhs, y, k));
        const GLDeviceCiphertext& in = source_tile ? *source_tile : tile;
        run_product(ctx, tile, square ? in : rhs_tile ? *rhs_tile : rhs, square, step, affine,
                    source_tile ? &*source_tile : nullptr);
        output = tile;
    }
    gl_device_finish_tiles(lhs, output);
    lhs.relabel(lhs.scale);
}

}  // namespace

void gl_device_product(GLDeviceContext& ctx, GLDeviceCiphertext& out, const GLDeviceCiphertext& lhs,
    const GLDeviceCiphertext& rhs, const GLRescaleStep& step, const GLProductAffine& affine) {
    const bool square = &lhs == &rhs;
    const GLDeviceCiphertext* source = nullptr;
    if (&out != &lhs) {
        const size_t level = out.level;
        const uint8_t bits = out.sprout_bits;
        gl_device_require(lhs.level >= level, "affine product: lhs is below the output boundary");
        if (lhs.sprout_bits == bits) {
            out = gl_device_allocate_active_like_at(ctx, lhs, level);
            source = &lhs;
        } else {
            out = gl_device_clone(ctx, lhs);
            gl_device_align_operand_inplace(ctx, out, level, bits);
        }
    }
    std::optional<GLDeviceCiphertext> rhs_owned, addend_owned;
    const auto aligned = [&](const GLDeviceCiphertext& in, std::optional<GLDeviceCiphertext>& owned)
        -> const GLDeviceCiphertext& { return gl_device_aligned_operand(ctx, in, out.level, out.sprout_bits, owned); };
    const GLDeviceCiphertext& r = !square ? aligned(rhs, rhs_owned) : source ? *source : out;
    GLProductAffine terms = affine;
    if (terms.addend) terms.addend = &aligned(*terms.addend, addend_owned);
    validate_product(ctx, out, r, step, terms, source);
    if (out.comps[0]->y_extent() == ctx.n()) run_full_product(ctx, out, r, square, step, terms, source);
    else run_product(ctx, out, r, square, step, terms, source);
    gl_device_compact_to_active_storage(out);
}

}  // namespace cuda_gl
