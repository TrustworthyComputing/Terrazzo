#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime_api.h>

#include "runtime/cuda_check.cuh"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/keyswitch/gl_keyswitch_host_utils.hpp"
#include "operations/bootstrap/gl_modraise.cuh"
#include "operations/bootstrap/gl_slice_x_kernels.hpp"
#include "operations/bootstrap/gl_device_bootstrap_transforms.hpp"
#include "runtime/gl_device_require.hpp"
#include "runtime/gl_device_memory.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

#include "gl/encoding/gl_encoding.hpp"
#include "math/modarith.hpp"

namespace cuda_gl {
namespace {

GLModRaiseBase make_lift(GLDeviceContext& ctx, const GLDeviceCiphertext& ct) {
    const GLNTTTables& tables = ctx.tables();
    GLModRaiseBase lift;
    lift.modulus = 1;
    for (size_t j = 0; j < kGlModRaiseMaxBase; ++j) {
        const uint64_t q = tables.modulus(j);
        const auto& split = tables.split_info(j);
        lift.q[j] = tables.smod(j).q;
        lift.q_inv[j] = tables.smod(j).q_inv;
        lift.inv_two[j] = gl_host_centered(split.inv_two, q);
        lift.inv_two_i[j] = gl_host_centered(split.inv_two_i, q);
        lift.modulus *= q;
        for (size_t c = 0; c < ct.comp_count(); ++c) {
            for (size_t part = 0; part < GLDevicePoly3D::kPartCount; ++part) {
                lift.src[c][j][part] = ct.comps[c]->plane(j, part);
            }
        }
    }
    const uint64_t q0 = tables.modulus(0);
    const uint64_t q1 = tables.modulus(1);
    lift.single_subtract = q0 < 2 * q1;
    lift.half = lift.modulus >> 1;
    lift.garner_mont = gl_host_to_mont_centered(
        mod_inverse(q0 % q1, q1), tables.host_mont(1));
    return lift;
}

GLCtSFinishTarget make_target(const GLNTTTables& tables, uint32_t limb,
                              size_t part, int32_t* out) {
    const uint64_t q = tables.modulus(limb);
    GLCtSFinishTarget target;
    target.out = out;
    target.r2 = tables.smod(limb).r2;
    target.r3 = gl_host_r_cubed_centered(q);
    target.i_root = tables.i_roots(limb)[part];
    target.limb = limb;
    target.part = static_cast<uint32_t>(part);
    return target;
}

}  // namespace

void gl_device_modraise_slice(GLDeviceContext& ctx, GLDeviceCiphertext& out, GLDeviceCiphertext& ct, const GLSliceXPlan& plan) {
    const auto lift = make_lift(ctx, ct);
    out.level = ctx.max_level();
    out.scale = ct.scale;
    out.side_base_slot = out.level + 1;
    out.side_limb_count = ctx.params().cts_aks_p_count + ctx.params().slice_x_p_count;
    for (size_t comp = 0; comp < 2; ++comp) {
        out.comps.emplace_back(new GLDevicePoly3D(ctx.n(), ctx.phi(), out.level + 1 + out.side_limb_count, 1));
        std::vector<GLCtSFinishTarget> targets;
        for (size_t z = 0; z <= out.level + out.side_limb_count; ++z) for (size_t part = 0; part < 2; ++part) {
            auto target = make_target(ctx.tables(), ctx.table_limb_of_slot(out, z), part, out.comps[comp]->plane(z, part));
            if (comp == 0) {
                const auto c = ctx.tables().smod(target.limb);
                target.r2 = smul(target.r2, plan.direct[z], c);
                target.r3 = smul(target.r3, plan.direct[z], c);
            }
            targets.push_back(target);
        }
        launch_slice_lift(lift, comp, targets.data(), targets.size(), ctx.tables().device_limb_tables(),
                          ctx.n() * ctx.phi());
    }
    out.mark_sprout_folded();
    out.set_state(GLDomain::Coeff, ct.message_state);
    std::vector<GLPlaneRef> planes;
    for (auto& comp : out.comps) for (size_t z = 0; z <= out.level + out.side_limb_count; ++z)
        for (uint32_t p = 0; p < 2; ++p)
            planes.push_back({comp->plane(z, p), ctx.table_limb_of_slot(out, z), p});
    gl_device_ntt({.planes = planes}, ctx.tables(), GLAxis::W, 1);
    gl_device_ntt({.planes = planes}, ctx.tables(), GLAxis::X, 1);
    out.set_state(GLDomain::EvalXW, ct.message_state);
}

GLCtSXOperator gl_device_make_cts_x_operator(GLDeviceContext& ctx,
                                     size_t level,
                                     long double transform_scale)
{
    gl_device_require(level <= ctx.max_level(), "gl_device_make_cts_x_operator: invalid level");
    const size_t n = ctx.n(), quarter = n / 4;
    gl_device_require(ctx.p_moduli().size() >= 2,
            "gl_device_make_cts_x_operator: side block wider than the P bank");
    gl_device_require(transform_scale > 0.0L, "gl_device_make_cts_x_operator: transform scale must be positive");

    unsigned __int128 side_product = 1;
    for (size_t j = 0; j < 2; ++j) {
        side_product *= ctx.p_moduli()[j];
    }
    gl_device_require(side_product <= (~static_cast<unsigned __int128>(0) >> 64),
            "gl_device_make_cts_x_operator: side product must fit 64 bits");
    const long double scale = static_cast<long double>(static_cast<uint64_t>(side_product));

    const auto main_limb = [&](size_t l) { return ctx.main_table_limb(static_cast<uint32_t>(l)); };
    const GLEncoding& q_pt = ctx.host().get_cts_x_inverse_left_plaintext_evalw(
        main_limb(level), scale, transform_scale);

    const GLEncoding& side_pt = ctx.host().get_cts_x_inverse_left_plaintext_evalw_side(
        2, scale, transform_scale);

    // The rounded Gaussian weights, verified against every Q residue (no re-encoding).
    const auto& tables = ctx.tables();
    const uint64_t p0 = ctx.p_moduli()[0], p1 = ctx.p_moduli()[1], p = p0 * p1;
    const uint64_t inv = mod_inverse(p0 % p1, p1);
    const auto crt = [&](uint64_t a, uint64_t b) {
        const uint64_t v = a + p0 * (((b + p1 - a % p1) * inv) % p1);
        return v > p / 2 ? int64_t(v) - int64_t(p) : int64_t(v);
    };
    std::vector<int64_t> weights(2 * quarter * n);
    unsigned __int128 max_l1 = 0;
    const auto magnitude = [](int64_t v) { return v < 0 ? uint64_t(-(v + 1)) + 1 : uint64_t(v); };
    for (size_t y = 0; y < n; ++y) {
        unsigned __int128 l1 = 0;
        for (size_t k = 0; k < quarter; ++k) {
            std::pair<uint64_t,uint64_t> ri[2];
            for (size_t j = 0; j < 2; ++j) {
                const auto& poly = side_pt[j];
                ri[j] = split_to_real_imag(poly.u(k,y,0), poly.v(k,y,0), tables.split_info(ctx.side_table_base() + j));
            }
            const std::pair<int64_t,int64_t> value{crt(ri[0].first,ri[1].first), crt(ri[0].second,ri[1].second)};
            weights[k * n + y] = value.first;
            weights[quarter * n + k * n + y] = value.second;
            l1 += magnitude(value.first); l1 += magnitude(value.second);
            for (size_t l = 0; l <= level; ++l) {
                const auto uv = signed_to_split(value, tables.split_info(l));
                const auto& poly = q_pt[main_limb(l)];
                gl_device_require(uv.first == poly.u(k,y,0) && uv.second == poly.v(k,y,0),
                    "CtS-X wide weights do not match the rounded Q operator");
            }
        }
        max_l1 = std::max(max_l1, l1);
    }
    gl_device_require(max_l1 != 0 && p < (uint64_t{1} << 63), "CtS-X wide operator has invalid bounds");
    // Guarantees signed int128 accumulation and an int64 quotient.
    const auto max_input = (((static_cast<unsigned __int128>(1) << 63) - 1) * p - p / 2) / max_l1;
    const uint64_t max_lift = static_cast<uint64_t>(std::min(max_input,
        (static_cast<unsigned __int128>(1) << 63) - 1));
    // |key error| <= 4 n^2 N A 39 / P (N = 2 n phi, A from the exact rounded X weights).
    const uint64_t half = ctx.entry_modulus() / 2;
    gl_device_require(4 * half <= max_lift, "CtS AKS: integer-X operand bound exceeded");
    const auto a = (static_cast<unsigned __int128>(4) * half * max_l1 + p / 2) / p;
    const auto required = a * (8 * n * n * uint64_t{2 * n * ctx.phi()} * 39);
    unsigned __int128 auxiliary = 1;
    for (size_t j = 0; j < ctx.params().cts_aks_p_count && auxiliary <= required; ++j)
        auxiliary = auxiliary > required / ctx.p_moduli()[j] ? required + 1 : auxiliary * ctx.p_moduli()[j];
    gl_device_require(ctx.params().getNoiseStddev() == 3.19 && auxiliary > required,
        "CtS AKS: P does not satisfy the deterministic key-error bound");
    return {gl_device_upload(weights.data(), weights.size() * sizeof(int64_t)), p, max_lift};
}

void gl_device_modraise_ctsx_consume(GLDeviceContext& ctx, GLDeviceCiphertext& out,
    GLDeviceCiphertext& ct, size_t level, const GLCtSXOperator& op) {
    const size_t n = ctx.n(), phi = ctx.phi();
    gl_device_require(&out != &ct && ct.comp_count() == 2 && ct.limb_count() >= 2 && ct.comps[0]->y_extent() == n &&
        (!ct.state_known || ct.domain == GLDomain::Coeff), "wide ModRaise/CtS-X requires a full coefficient pair");
    const auto& tables = ctx.tables();
    const auto base = make_lift(ctx, ct);
    gl_device_require(4 * base.half <= op.max_lift, "CtS-X wide accumulator/quotient bound exceeded");
    const size_t rows = n * phi, count = n * rows;
    const auto lifted = gl_device_make_buffer(2 * count * sizeof(int64_t), nullptr);
    const auto quotients = gl_device_make_buffer(4 * count * sizeof(int64_t), nullptr);
    out = GLDeviceCiphertext{}; out.level = level; out.scale = ct.scale; out.exact_scale = ct.exact_scale;
    for (size_t comp = 0; comp < 2; ++comp) {
        launch_ctsx_wide(base, comp, static_cast<int64_t*>(lifted.get()),
            static_cast<const int64_t*>(op.weights.get()), op.divisor,
            static_cast<int64_t*>(quotients.get()) + comp * 2 * count, n, phi);
        ct.comps[comp].reset();
    }
    const size_t pc = ctx.params().cts_aks_p_count;
    out.side_base_slot = level + 1; out.side_limb_count = pc;
    for (size_t comp = 0; comp < 2; ++comp) {
        out.comps.emplace_back(new GLDevicePoly3D(n, phi, level + 1 + pc, n));
        std::vector<GLCtSFinishTarget> targets;
        for (size_t l = 0; l <= level + (comp ? pc : 0); ++l) for (size_t part = 0; part < 2; ++part)
            targets.push_back(make_target(tables, ctx.table_limb_of_slot(out,l), part, out.comps[comp]->plane(l,part)));
        launch_ctsx_expand(static_cast<const int64_t*>(quotients.get()) + comp * 2 * count, targets, tables);
    }
    out.mark_sprout_folded();
}

}  // namespace cuda_gl
