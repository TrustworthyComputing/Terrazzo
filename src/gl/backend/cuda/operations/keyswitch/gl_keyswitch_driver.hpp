#ifndef CUDA_GL_KEYSWITCH_DRIVER_HPP
#define CUDA_GL_KEYSWITCH_DRIVER_HPP

#include "runtime/gl_device_require.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

#include <cuda_runtime_api.h>

#include "runtime/cuda_check.cuh"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "gl/context/gl_key_seed.hpp"
#include "runtime/gl_device_ciphertext.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "operations/keyswitch/gl_keyswitch_state.hpp"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "operations/keyswitch/gl_keyswitch_host_utils.hpp"
#include "runtime/gl_device_plane_ops.hpp"
#include "math/modarith.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {
// The grafted tail: a bridge (odd Galois accumulator, no shadow key products) grows its sprout after /P, drops the
// borrowed t and, galois_direct, adds the direct terms.
void sprout_moddown(GLKeyswitchData& im, const GLModDownOperands& moddown, const GLKeyswitchComponent& b,
    const GLKeyswitchComponent& a, bool a_add, const GLKeyswitchRescaleTail& tail, size_t sprout_limbs,
    bool galois_direct, cudaStream_t stream, const GLRescaleTables* bridge = nullptr);
namespace {

// Positions: Q, P, then a grafted driver's shadow primes.
int32_t* acc(const GLKeyswitchData& im, int32_t* base, size_t role, size_t z) {
    const size_t qc = im.geometry.q_count();
    if (im.big_output_accumulators) {
        gl_device_require<std::logic_error>(z >= qc,
            "streaming big Q accumulator must use its output plane");
        return base + (role * im.geometry.p_count() + z - qc) * im.elems;
    }
    return base + (role * (im.geometry.qp_count() + im.shadow_count) + z) * im.elems;
}

int32_t* src(const GLKeyswitchData& im, int32_t* base,
             size_t d, size_t part, size_t i) {
    return base + (im.acc_planes + 2 * im.geometry.digits[d][i] + part) * im.elems;
}

int32_t* src_shadow(const GLKeyswitchData& im, int32_t* base, size_t part, size_t j) {
    return base + (im.acc_planes + 2 * (im.geometry.q_count() + j) + part) * im.elems;
}

int32_t* dig(const GLKeyswitchData& im, int32_t* base,
             size_t d, size_t part, size_t j) {
    if (im.galois_tiles && j > im.geometry.digits[d].front()) j -= im.geometry.digits[d].size();
    return base + (im.acc_planes + im.src_planes + (d * 2 + part) * im.dig_stride + j) * im.elems;
}

int32_t* conv(const GLKeyswitchData& im, int32_t* base, size_t role, size_t j) {
    const size_t stored_role = im.big_output_accumulators ? role % 2 : role;
    return base + (im.acc_planes + im.conv_base +
                   stored_role * im.geometry.q_count() + j) * im.elems;
}

GLModDownOperands bind_moddown(const GLKeyswitchData& im, int32_t* base,
                               const GLMutablePlanePairs& b,
                               const GLMutablePlanePairs& a, bool a_add) {
    GLModDownOperands result{};
    result[0].output = b;
    result[1].output = a;
    for (size_t comp = 0; comp < result.size(); ++comp) {
        auto& component = result[comp];
        component.add = !im.big_output_accumulators && (comp == 0 || a_add);
        for (size_t z = 0; z < im.geometry.qp_count() + im.shadow_count; ++z) {
            const bool output_q = im.big_output_accumulators && z < im.geometry.q_count();
            component.accumulator.push_back(
                output_q ? component.output.u[z] : acc(im, base, 2 * comp, z),
                output_q ? component.output.v[z] : acc(im, base, 2 * comp + 1, z));
        }
        for (size_t j = 0; j < im.geometry.q_count(); ++j)
            component.correction.push_back(conv(im, base, 2 * comp, j),
                                          conv(im, base, 2 * comp + 1, j));
    }
    return result;
}

// own_limbs: each digit's own limbs are also forward transformed from its sources.
template <typename Source>
void modup_limb_batch(const GLKeyswitchData& im, int32_t* base, size_t w, Source source,
                      cudaStream_t stream, bool own_limbs = false, size_t sprout_limbs = 0, size_t folded = 0) {
    const size_t z0 = w * im.batch_positions;
    const size_t ws = std::min(im.batch_positions, im.geometry.qp_count() - z0);
    const size_t digits = im.geometry.digit_count();
    const GLKeyswitchTables& level = *im.prepared;
    const auto plan = [&](size_t d) { return level.digit_tables[d * im.limb_batches + w]->device_plan(); };
    GLModUpDigitBatch batch{};
    size_t count = 0, converted = 0;
    std::vector<GLPlaneRef> planes, own;
    for (size_t d = 0; d < digits; ++d) {
        const auto& digit = im.geometry.digits[d];
        for (size_t i = 0; own_limbs && i < digit.size(); ++i) {
            if (digit[i] < z0 || digit[i] >= z0 + ws) continue;
            for (uint32_t part = 0; part < 2; ++part)
                own.push_back({dig(im, base, d, part, digit[i] - z0), im.geometry.table_limb(digit[i]), part,
                               source(d, part, i)});
        }
        const auto& dst = level.digit_batch_dst[d * im.limb_batches + w];
        for (uint32_t z : dst)
            for (uint32_t part = 0; part < 2; ++part)
                planes.push_back({dig(im, base, d, part, z - z0), im.geometry.table_limb(z), part});
        if (count == kGlModUpDigitBatchMax) {
            gl_device_modup_bconv_slice(batch, count, im.tables.device_limb_tables(), im.elems, stream);
            batch = {};
            converted += count;
            count = 0;
        }
        if (dst.empty()) continue;
        auto& args = batch.args[count];
        for (size_t i = 0; i < digit.size(); ++i) args.src_u[i] = source(d, 0, i), args.src_v[i] = source(d, 1, i);
        for (size_t j = 0; j < dst.size(); ++j)
            args.dst_u[j] = dig(im, base, d, 0, dst[j] - z0), args.dst_v[j] = dig(im, base, d, 1, dst[j] - z0);
        batch.plans[count++] = plan(d);
        if (im.sprout_bits == 0) continue;
        args.sh_dst = level.fused_dst + im.geometry.q_count();
        args.shadow_count = static_cast<int>(sprout_limbs);
        args.mask = im.fc.mask;
        for (size_t j = 0; j < sprout_limbs; ++j) {
            args.sh_u[j] = dig(im, base, d, 0, ws + j);
            args.sh_v[j] = dig(im, base, d, 1, ws + j);
            planes.push_back({args.sh_u[j], level.shadow_limbs[j], 0});
            planes.push_back({args.sh_v[j], level.shadow_limbs[j], 1});
        }
        if (d != 0) {
            std::copy(level.dhat_mod_sprout[d].begin(), level.dhat_mod_sprout[d].end(), args.dhat_mod_sprout);
            continue;
        }
        const size_t alpha = im.geometry.digits[0].size();
        args.src_u[alpha] = src_shadow(im, base, 0, 0);
        args.src_v[alpha] = src_shadow(im, base, 1, 0);
        args.extra = 1;
        args.u_mod_sprout = static_cast<uint32_t>(im.u);
        if (!folded) continue;
        for (size_t j = 0; j < folded; ++j)
            args.fold_u[j] = src_shadow(im, base, 0, j), args.fold_v[j] = src_shadow(im, base, 1, j);
        args.fold = im.fc;
        args.fold.shadow_count = static_cast<int>(folded);
        args.inv_u = static_cast<uint32_t>(im.inv_u);
    }
    converted += count;
    if (count) gl_device_modup_bconv_slice(batch, count, im.tables.device_limb_tables(),
        im.elems, stream);
    std::vector<GLPlaneRef> x = converted ? planes : std::vector<GLPlaneRef>{};
    x.insert(x.end(), own.begin(), own.end());
    if (!x.empty()) launch_axis(false, GLNTTDirection::kForward, x, im.tables, stream, im.tile_extent);
    for (GLPlaneRef plane : own) planes.push_back({plane.ptr, plane.limb, plane.part});
    if (!planes.empty())
        launch_axis(true, GLNTTDirection::kForward, planes, im.tables, stream, im.tile_extent);
}

void inverse_moddown_sources(const GLKeyswitchData& im, std::span<const GLModDownComponent> operands,
                             size_t departing, size_t extent, cudaStream_t stream,
                             size_t sprout_limbs = 0, std::vector<GLPlaneRef> planes = {}) {
    const auto& level = *im.prepared;
    append_accumulator_transforms(planes, operands, im.geometry.p_limbs, im.geometry.q_count());
    append_accumulator_transforms(planes, operands,
        {level.shadow_limbs.begin(), level.shadow_limbs.begin() + sprout_limbs}, im.geometry.qp_count());
    for (size_t d = 0; d < departing; ++d)
        for (const auto& component : operands)
            append_transform_pair(planes, component.accumulator, level.drop_tables[d].position,
                                  level.drop_tables[d].limb);
    launch_inverse_wx(planes, im.tables, stream, extent);
}

// ModDown by P, joined with the tail's departing Q limbs and scaled by its factor.
void joint_moddown_rescale(
    GLKeyswitchData& im, std::span<const GLModDownComponent> operands,
    const GLKeyswitchRescaleTail& tail, GLModDownTransform transform, size_t extent,
    bool combined_product, bool dropped_q_preinverted, cudaStream_t stream,
    const GLModDownOutput* output = nullptr) {
    const size_t qc = im.geometry.q_count();
    const size_t pc = im.geometry.p_count();
    const size_t k = tail.drop_count;
    const auto& drops = im.prepared->drop_tables;
    const bool additive = std::all_of(operands.begin(), operands.end(),
        [](const GLModDownComponent& component) { return component.add; });
    gl_device_require(!(k > drops.size()) && tail.factor != 0,
        "joint ModDown rescale: invalid drop count/factor");
    gl_device_require(!combined_product || additive,
        "joint ModDown rescale: combined product requires additive outputs");
    gl_device_require(!dropped_q_preinverted || (combined_product && k != 0),
        "joint ModDown rescale: pre-inverted dropped Q requires a combined-product ModDown");
    const size_t surv = qc - k;
    validate_moddown_operands(operands, qc, im.geometry.qp_count(), "joint ModDown rescale");
    const auto& constants = rational_rescale_constants(*im.rational_rescale_cache,
        im.tables, im.geometry.q_limbs, drops, /*sprout_bits=*/0, k, /*grow=*/0, /*shrink=*/0,
        &im.prepared->p_mod_q);

    std::vector<GLPlaneRef> inverse;
    std::vector<GLLinearPlane> p_direct;
    std::vector<GLBConvPtrs> stages;
    std::vector<GLModDownEpilogue> epilogues;
    for (const auto& component : operands) {
        const bool add = !combined_product && component.add;
        auto& stage = stages.emplace_back(
            prepare_bconv_stage(component.accumulator, qc, pc, component.correction));
        for (size_t d = 0; d < k; ++d) {
            const GLRescaleDropTables& dt = drops[d];
            stage.src_u[pc + d] = component.accumulator.u[dt.position];
            stage.src_v[pc + d] = component.accumulator.v[dt.position];
            append_transform_pair(inverse, component.accumulator, dt.position, dt.limb);
            if (!add) continue;
            append_transform_pair(inverse, component.output, dt.position, dt.limb);
            push_p_direct(p_direct, {component.accumulator.u[dt.position], component.accumulator.v[dt.position]},
                {component.output.u[dt.position], component.output.v[dt.position]},
                im.prepared->p_mont_q[dt.position], im.tables.smod(dt.limb));
        }
        for (size_t j = 0; j < surv; ++j) {
            const uint64_t q = im.tables.modulus(im.geometry.q_limbs[j]);
            const int32_t m = scale_rational_rescale_constant(constants.m_mont[j], tail.factor, 1, q);
            const int32_t n = add ? scale_rational_rescale_constant(constants.n_mont[j], tail.factor, 1, q) : 0;
            for (size_t part = 0; part < 2; ++part)
                epilogues.push_back({part ? component.accumulator.v[j] : component.accumulator.u[j],
                    part ? component.output.v[j] : component.output.u[j], m, n});
        }
    }
    if (output) for (size_t i = 0; i < epilogues.size(); ++i) epilogues[i].output = output + i;
    if (!dropped_q_preinverted) launch_inverse_wx(inverse, im.tables, stream, extent);
    launch_linear(p_direct, im.elems, false, stream);
    const bool fuse_resplit = k == 0 || additive;
    gl_device_moddown(stages, im.prepared->moddown_tables[k]->device_plan(),
        {im.geometry.q_limbs.begin(), im.geometry.q_limbs.begin() + surv}, epilogues,
        im.tables, extent, stream, fuse_resplit ? transform : GLModDownTransform::kXW);
}

void moddown_to_output(GLKeyswitchData& im, std::span<const GLModDownComponent> ops,
    const GLKeyswitchRescaleTail& tail, GLDomain output, size_t extent, cudaStream_t stream,
    bool combined = false, bool move_q = true, const GLModDownOutput* store = nullptr) {
    std::vector<GLPlaneRef> planes;
    if (move_q) append_accumulator_transforms(planes, ops, im.geometry.q_limbs);
    launch_domain(planes, GLDomain::EvalXW, output, im.tables, stream, extent);
    const size_t departing = combined ? tail.drop_count : 0;
    inverse_moddown_sources(im, ops, departing, extent, stream);
    joint_moddown_rescale(im, ops, tail, output == GLDomain::EvalXW ? GLModDownTransform::kWX
        : output == GLDomain::EvalW ? GLModDownTransform::kW : GLModDownTransform::kNone,
        extent, combined, departing != 0, stream, store);
}

void require_term(const GLKeyswitchData& im, const GLConstPlanePairs& units,
                  const GLKeyswitchKey* key, size_t plane_words,
                  const GLMutablePlanePairs& b, const GLMutablePlanePairs& a) {
    const size_t qc = im.geometry.q_count();
    gl_device_require(units.paired() && b.paired() && a.paired() && units.size() == qc && b.size() == qc &&
        a.size() == qc && key && key->digit_count() == im.geometry.digit_count() &&
        key->qp_count() == im.geometry.qp_count() && key->plane_words() == plane_words,
        "gl_device_keyswitch: term, output or key shape mismatch");
}

bool tail_ok(const GLKeyswitchData& im, const GLKeyswitchRescaleTail& tail) {
    return !im.prepared->drop_tables.empty() && tail.factor != 0 &&
        !(tail.drop_count > im.prepared->drop_tables.size());
}

}  // namespace

namespace {

struct GaloisTileKey {
    const GLKeyswitchKey& key;
    size_t offset;
    const int32_t* plane(size_t d, size_t z, size_t comp, size_t part) const {
        const int32_t* p = key.plane(d, z, comp, part);
        return p ? p + offset : nullptr;
    }
};

struct WRotationKey {
    const GLWRotationKeys& key;
    size_t step;
    const GLKeyswitchGeometry& geometry;
    const int32_t* plane(size_t d, size_t z, size_t comp, size_t part) const {
        return key.full_plane_for_rotation(step, d, geometry.key_limb(z), comp, part);
    }
};

// A combined accumulator adds P times its direct term on QP and the term on the shadows (the sprout key carries P^-1).
template <class Key>
void modup_keymult(
    GLKeyswitchData& im, int32_t* base, const GLModDownOperands& moddown,
    const GLConstPlanePairs& units, const GLConstPlanePairs& shadows,
    const Key& key, const GLSproutKey* sprout, const GLKeyswitchProduct* product,
    bool acc_add, bool combined, const GLKeyswitchComponent& b, const GLKeyswitchComponent* a,
    size_t folded, size_t sprout_limbs,
    GLDomain input, uint32_t w_step, cudaStream_t stream) {
    const GLKeyswitchTables& level = *im.prepared;
    const auto& shadow_limbs = level.shadow_limbs;
    const uint32_t product_rhs_y_mask = product == nullptr
        ? ~uint32_t{0}
        : gl_tile_repeat_y_mask(im.tile_extent, product->rhs_y_extent);
    const size_t qc = im.geometry.q_count();
    const size_t qp = im.geometry.qp_count();
    const size_t digits = im.geometry.digit_count();
    gl_device_require(!sprout || (folded >= 1 && folded <= shadow_limbs.size() &&
        sprout_limbs >= 1 && sprout_limbs <= shadow_limbs.size()),
        "sprout keyswitch: invalid shadow prefix");
    const auto factor = [&](size_t pos) {
        return product->factor_mont.empty() ? im.tables.smod(im.geometry.q_limbs[pos]).one_mont
                                            : product->factor_mont[pos];
    };
    if (input != GLDomain::Coeff) {
        GLKeyswitchSources sources;
        const auto add = [&](int32_t* u, int32_t* v, uint32_t limb, size_t pos,
                             const GLConstPlanePairs& input, size_t index) {
            if (product) sources.add(u, v, limb, *product, pos, factor(pos));
            else sources.add(u, v, limb, input.u[index], input.v[index]);
        };
        for (size_t j = 0; j < folded; ++j)
            add(src_shadow(im, base, 0, j), src_shadow(im, base, 1, j), shadow_limbs[j],
                qc + j, shadows, j);
        for (size_t d = 0; d < digits; ++d)
            for (size_t i = 0; i < im.geometry.digits[d].size(); ++i) {
                const uint32_t pos = im.geometry.digits[d][i];
                add(src(im, base, d, 0, i), src(im, base, d, 1, i), im.geometry.q_limbs[pos],
                    pos, units, pos);
            }
        sources.to_coeff(im.tables, im.tile_extent, input == GLDomain::EvalW, stream, product_rhs_y_mask);
    }
    const size_t fold = sprout && input != GLDomain::Coeff ? folded : 0;
    const size_t last = (qp - 1) / im.batch_positions;
    for (size_t w = 0; w <= last; ++w) {
        const size_t z0 = w * im.batch_positions;
        const size_t ws = std::min(im.batch_positions, qp - z0);
        const size_t batch_sprout_limbs = w == last ? sprout_limbs : 0;
        modup_limb_batch(im, base, w, [&](size_t d, size_t part, size_t i) -> const int32_t* {
            if (input != GLDomain::Coeff) return src(im, base, d, part, i);
            const uint32_t pos = im.geometry.digits[d][i];
            return part ? units.v[pos] : units.u[pos];
        }, stream, input != GLDomain::EvalXW, batch_sprout_limbs, fold);

        std::vector<GLKeyMultTarget> targets;
        targets.reserve(2 * (ws + batch_sprout_limbs));
        for (size_t local = 0; local < ws + batch_sprout_limbs; ++local) {
            const size_t z = local < ws ? z0 + local : qp + local - ws;
            const uint32_t own = own_digit_bit(im.geometry, z);
            const auto planes = [&](size_t d) -> std::array<const int32_t*, 2> {
                if (((own >> d) & 1u) && !product && input == GLDomain::EvalXW) return {units.u[z], units.v[z]};
                return {dig(im, base, d, 0, local), dig(im, base, d, 1, local)};
            };
            const std::array<int32_t*, 2> acc_b{moddown[0].accumulator.u[z], moddown[0].accumulator.v[z]};
            const std::array<int32_t*, 2> acc_a{moddown[1].accumulator.u[z], moddown[1].accumulator.v[z]};
            auto pair = z < qp
                ? make_keymult_args(key, z, im.geometry.table_limb(z), digits, planes, acc_b, acc_a)
                : make_keymult_args(*sprout, z - qp, shadow_limbs[z - qp], digits, planes,
                                    acc_b, acc_a);
            for (auto& tg : pair) tg.add = acc_add ? 1 : 0;
            pair = keymult_limb_targets(pair, own, product, z, product && own ? factor(z) : 0);
            for (size_t part = 0; part < 2; ++part) {
                auto& tg = pair[part];
                tg.source_w_step = w_step;
                if constexpr (std::is_same_v<Key, GaloisTileKey>)
                    for (size_t d = 0; d < digits; ++d) tg.seed_elem[d] = key.key.seed_element(d, z, part);
                if (combined && (z < qc || z >= qp)) {
                    const bool unit = z < qc;
                    const size_t j = unit ? z : z - qp;
                    const auto& out_b = unit ? b.units : b.shadows;
                    const auto* out_a = a == nullptr ? nullptr : unit ? &a->units : &a->shadows;
                    bind_direct_term(tg, part, product, unit ? z : qc + j,
                        product ? factor(unit ? z : qc + j) : 0,
                        part ? out_b.v[j] : out_b.u[j],
                        out_a ? (part ? out_a->v[j] : out_a->u[j]) : nullptr,
                        unit ? level.p_mont_q[z] : im.tables.smod(shadow_limbs[j]).one_mont);
                }
                targets.push_back(tg);
            }
        }
        if constexpr (std::is_same_v<Key, GaloisTileKey>) {
            const GLKeySeedArgs seed = keyswitch_seed_args(key.key);
            gl_device_keymult_launch(targets, static_cast<int>(digits), im.tables.device_limb_tables(), im.tables.n(),
                                     im.tables.phi(), im.tile_extent, stream, ~uint32_t{0}, &seed,
                                     static_cast<uint32_t>(key.offset / 16));
            continue;
        }
        gl_device_keymult_launch(targets, static_cast<int>(digits), im.tables.device_limb_tables(), im.tables.n(),
                                 im.tables.phi(), im.tile_extent, stream, product_rhs_y_mask);
    }
}

}  // namespace
}  // namespace cuda_gl

#endif  // CUDA_GL_KEYSWITCH_DRIVER_HPP
