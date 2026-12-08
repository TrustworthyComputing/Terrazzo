#include "runtime/gl_device_require.hpp"
#include "math/modular/smod.cuh"
#include "operations/keyswitch/gl_device_keyswitch.hpp"
#include "operations/keyswitch/gl_keyswitch_host_utils.hpp"

namespace cuda_gl {
void gl_device_rational_rescale(
    GLDeviceContext& ctx, size_t level, size_t sprout_bits, size_t drop_count, size_t grow_bits, size_t shrink_bits,
    const std::vector<GLKeyswitchComponent>& comps, size_t y_extent,
    uint64_t input_scalar_a, uint64_t input_scalar_b, cudaStream_t stream,
    std::span<const GLAffineRescalePlane> affine, double source_bits) {
    // Components round independently: a delayed-relinearization accumulator reuses the two-component kernels.
    if(comps.size()>2) {
        const size_t planes=affine.empty()?0:affine.size()/comps.size();
        for(size_t begin=0;begin<comps.size();begin+=2) {
            const size_t count=std::min<size_t>(2,comps.size()-begin);
            std::vector<GLKeyswitchComponent> part(comps.begin()+begin,comps.begin()+begin+count);
            gl_device_rational_rescale(ctx,level,sprout_bits,drop_count,grow_bits,shrink_bits,part,y_extent,
                input_scalar_a,input_scalar_b,stream,affine.subspan(begin*planes,count*planes),source_bits);
        }
        return;
    }
    const size_t tile = y_extent == ctx.n() && affine.empty()
        ? 2 * gl_device_keyswitch_tile(ctx, level, sprout_bits) : y_extent;
    if (tile < y_extent) {
        GLScratch memory(ctx.scratch(), gl_device_rescale_scratch_bytes(ctx, level, tile, comps.size()), stream);
        for (size_t y = 0; y < y_extent; y += tile) {
            std::vector<GLKeyswitchComponent> part;
            for (const auto& c : comps) part.push_back(c.offset(y * ctx.n() * ctx.phi()));
            gl_device_rational_rescale(ctx, level, sprout_bits, drop_count, grow_bits, shrink_bits, part, tile,
                input_scalar_a, input_scalar_b, stream, {}, source_bits);
        }
        return;
    }
    auto& data = ctx.rescale_tables_at(level);
    const size_t elems = ctx.n() * ctx.phi() * y_extent;
    if (sprout_bits > 31) throw std::invalid_argument("gl_device_rational_rescale: invalid sprout_bits");
    const size_t qc = data.q_limbs.size();
    // A sprout-free rescale without a grow has no shadow planes.
    const size_t sc = sprout_bits || grow_bits ? data.shadow_limbs.size() : 0;
    const auto source_count = !sprout_bits ? std::optional<size_t>(0)
        : source_bits == -1.0 ? std::optional<size_t>(sc)
        : gl_certified_shadow_prefix(data.shadow_crt, source_bits);
    gl_device_require(source_count.has_value() && (source_bits == -1.0 || source_bits >= 0.0),
        "rational rescale: source bound exceeds shadow capacity");
    const size_t k = drop_count;
    const size_t c = grow_bits;
    gl_device_require(k <= data.drop_tables.size(),
        "gl_device_rational_rescale: drop count out of range");
    gl_device_require(!comps.empty() && comps.size() <= 2,
        "gl_device_rational_rescale: one or two components are supported");
    const size_t surv = qc - k;
    gl_device_require(affine.empty() || affine.size() == 2 * comps.size() * (qc + sc),
        "gl_device_rational_rescale: invalid affine planes");
    gl_device_require(surv != 0,
        "gl_device_rational_rescale: nothing survives");
    for (const GLKeyswitchComponent& cm : comps) {
        gl_device_require(cm.units.u.size() == qc && cm.units.v.size() == qc && cm.shadows.u.size() == sc &&
            cm.shadows.v.size() == sc,
            "gl_device_rational_rescale: plane list shape mismatch");
    }
    gl_device_require(sprout_bits + c <= 31 && shrink_bits <= sprout_bits + c,
        "gl_device_rational_rescale: invalid rational rescale");
    gl_device_require(input_scalar_a != 0 && input_scalar_b != 0,
        "gl_device_rational_rescale: zero input scalar");
    const size_t bytes = gl_device_rescale_scratch_bytes(ctx, level, y_extent, comps.size());
    GLScratch workspace(ctx.scratch(), bytes, stream);
    int32_t* const scratch = workspace.data();
    const auto corr = [&](size_t comp, size_t j, size_t part) {
        return scratch + (2 * (comp * qc + j) + part) * elems;
    };

    const auto& constants = rational_rescale_constants(*data.rational_rescale_cache,
        ctx.tables(), data.q_limbs, data.drop_tables, sprout_bits, k, c,
        0, nullptr);
    const auto& m_mont = constants.m_mont;

    {
        std::vector<GLPlaneRef> planes;
        std::vector<GLAffineRescalePlane> inputs;
        size_t comp = 0;
        for (const GLKeyswitchComponent& cm : comps) {
            for (size_t d = 0; d < k; ++d) {
                const size_t pos = data.drop_tables[d].position;
                append_transform_pair(planes, cm.units, pos, data.drop_tables[d].limb);
                if (!affine.empty()) for (size_t part = 0; part < 2; ++part)
                    inputs.push_back(affine[(comp * (qc + sc) + pos) * 2 + part]);
            }
            for (size_t j = 0; j < *source_count; ++j) {
                append_transform_pair(planes, cm.shadows, j, data.shadow_limbs[j]);
                if (!affine.empty()) for (size_t part = 0; part < 2; ++part)
                    inputs.push_back(affine[(comp * (qc + sc) + qc + j) * 2 + part]);
            }
            ++comp;
        }
        if (affine.empty()) launch_inverse_wx(planes, ctx.tables(), stream, y_extent);
        else {
            const GLNTTLaunch launch{.planes = planes, .dir = GLNTTDirection::kInverse, .stream = stream};
            gl_device_ntt_w(launch, ctx.tables(), y_extent, inputs);
            gl_device_ntt(launch, ctx.tables(), GLAxis::X, y_extent);
        }
    }

    std::array<GLMutablePlanePairs, 2> corrections;
    for (size_t comp = 0; comp < comps.size(); ++comp)
        for (size_t j = 0; j < surv; ++j) corrections[comp].push_back(corr(comp, j, 0), corr(comp, j, 1));
    // Shadows are read in Coeff, then rewritten as the relift by the same block.
    GLSproutModDownArgs ra = sprout_moddown_args(data, constants, sprout_bits, k, c, shrink_bits,
        {&comps[0].units, comps.size() == 2 ? &comps[1].units : nullptr},
        {&comps[0].shadows, comps.size() == 2 ? &comps[1].shadows : nullptr}, 0,
        {&corrections[0], &corrections[1]}, {&comps[0], comps.size() == 2 ? &comps[1] : nullptr});
    for (size_t d = 0; d < k; ++d) {
        const uint64_t q = data.drop_tables[d].modulus;
        ra.d_re_factor[d] = scale_rational_rescale_constant(ra.d_re_factor[d], input_scalar_a, input_scalar_b, q);
        ra.d_im_factor[d] = scale_rational_rescale_constant(ra.d_im_factor[d], input_scalar_a, input_scalar_b, q);
    }
    for (size_t j = 0; j < surv; ++j) ra.finish_m_mont[j] = ctx.tables().smod(data.q_limbs[j]).one_mont;
    GLModUpPlan plan{};
    plan.dst = data.fused_dst;
    plan.k_out = static_cast<int>(qc);
    ra.fold = data.shadow_crt;
    ra.fold.shadow_count = static_cast<int>(*source_count);
    ra.inv_p_mod_sprout = input_scalar_a * input_scalar_b;
    launch_sprout_moddown(ra, plan, ctx.tables().device_limb_tables(), elems, stream, ctx.n());

    std::vector<GLPlaneRef> planes;
    std::vector<GLModDownEpilogue> fins;
    for (int comp = 0; comp < comps.size(); ++comp) {
        const GLKeyswitchComponent& cm = comps[comp];
        for (size_t j = 0; j < surv; ++j) {
            const auto& sm = ctx.tables().smod(data.q_limbs[j]);
            const int32_t finish = smul(m_mont[j],
                data.inverse_pow2.at(shrink_bits).at(j), sm.q, sm.q_inv);
            append_moddown_epilogue(planes, fins, data.q_limbs[j],
                {corr(comp, j, 0), corr(comp, j, 1)},
                {cm.units.u[j], cm.units.v[j]}, finish,
                scale_rational_rescale_constant(finish, input_scalar_a, input_scalar_b, sm.q));
        }
        for (size_t j = 0; j < (shrink_bits == sprout_bits + c ? 0 : sc); ++j)
            append_moddown_epilogue(planes, fins, data.shadow_limbs[j],
                {cm.shadows.u[j], cm.shadows.v[j]});
    }
    if (affine.empty()) {
        gl_device_ntt_w({.planes = planes, .stream = stream}, ctx.tables(), y_extent, fins, true);
    } else {
        std::vector<GLAffineRescalePlane> batch(planes.size());
        const size_t component_planes = planes.size() / comps.size();
        for (size_t i = 0; i < batch.size(); ++i) {
            const size_t index = i % component_planes;
            if (index < 2 * surv) batch[i] = affine[(i / component_planes) * 2 * (qc + sc) + index];
            static_cast<GLModDownEpilogue&>(batch[i]) = fins[i];
        }
        gl_device_ntt_w({.planes = std::move(planes), .stream = stream}, ctx.tables(), y_extent, batch);
    }
}

}  // namespace cuda_gl
