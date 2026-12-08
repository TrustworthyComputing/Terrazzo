// The small keyswitch: one key shared over Y, plain or grafted (exact /P through the shadow CRT, grow, ordered drops
// and shrink), with or without a fused rescale, a product input or a bridge onto a new sprout.
#include "operations/keyswitch/gl_keyswitch_driver.hpp"

namespace cuda_gl {

namespace {

// Keys and upper digits are centered, the bottom digit's sprout lies in [0, 2^sprout_bits), hence D + 1.
double sprout_keymult_bits(const GLKeyswitchData& im) {
    const size_t n = im.tables.n(), phi = im.tables.phi();
    const double conv = std::log2(4.0 * static_cast<double>(n) * static_cast<double>(phi + 1));
    return conv + 2.0 * (static_cast<double>(im.sprout_bits) - 1.0) +
        std::log2(static_cast<double>(im.geometry.digit_count() + 1));
}

// The combined accumulator's sprout limbs hold P^-1 keymult + d; the tail subtracts P^-1 times the P bank's correction.
size_t plan_sprout_accumulator(const GLKeyswitchData& im, double mac_bits, double direct_bits) {
    gl_device_require(std::isfinite(mac_bits) && mac_bits > 0.0 && std::isfinite(direct_bits) && direct_bits >= 0.0,
        "sprout keyswitch: accumulator bounds must be proven");
    double combined_bits = mac_bits;
    if (direct_bits > 0.0) {
        const double hi = std::max(mac_bits, direct_bits), lo = std::min(mac_bits, direct_bits);
        combined_bits = hi + std::log2(1.0 + std::exp2(lo - hi));
    }
    const auto count = gl_certified_shadow_prefix(im.fc, combined_bits);
    if (!count)
        throw std::invalid_argument("sprout keyswitch: the keymult (" + std::to_string(mac_bits) +
            " bits) with the direct term (" + std::to_string(direct_bits) +
            " bits) exceeds the shadow CRT range; provision more shadow primes");
    return *count;
}

void validate_sprout_term(
    const GLKeyswitchData& im, const GLKeyswitchTerm& term,
    const GLKeyswitchComponent& b, const GLKeyswitchComponent& a,
    bool product, const GLKeyswitchRescaleTail& tail) {
    const auto& material = *term.sprout;
    const size_t qc = im.geometry.q_count(), sc = im.shadow_count;
    const size_t n = im.tables.n(), phi = im.tables.phi();
    const auto output = [&](const auto& component) { return component.units.valid(qc) && component.shadows.valid(sc); };
    if (tail.drop_count > im.prepared->drop_tables.size() ||
        tail.grow_bits > 31 - im.sprout_bits || tail.shrink_bits > im.sprout_bits + tail.grow_bits ||
        (tail.drop_count == 0 &&
         (tail.grow_bits != 0 || (product && tail.shrink_bits != 0))))
        throw std::invalid_argument("sprout keyswitch: invalid fused rational rescale");
    if (material.tables != &im.tables || material.sprout_bits != im.sprout_bits ||
        material.geometry.q_limbs != im.geometry.q_limbs ||
        material.geometry.p_limbs != im.geometry.p_limbs ||
        material.geometry.digits != im.geometry.digits ||
        material.shadows != im.prepared->shadow_limbs ||
        !material.key || !material.storage ||
        material.plane_words != n * phi ||
        material.key->plane_words() != material.plane_words ||
        material.key->digit_count() != im.geometry.digit_count() ||
        material.key->qp_count() != im.geometry.qp_count())
        throw std::invalid_argument("sprout keyswitch: incompatible key material");
    if (!output(b) || !output(a) || (!product && (!term.units.valid(qc) || !term.shadows.valid(sc))))
        throw std::invalid_argument("sprout keyswitch: plane list shape/null mismatch");
}

}  // namespace

void sprout_moddown(
    GLKeyswitchData& im, const GLModDownOperands& moddown,
    const GLKeyswitchComponent& b, const GLKeyswitchComponent& a, bool a_add,
    const GLKeyswitchRescaleTail& tail, size_t sprout_limbs, bool galois_direct,
    cudaStream_t stream, const GLRescaleTables* bridge) {
    const auto direct = [&](size_t comp) { return galois_direct && (comp == 0 || a_add); };
    const GLKeyswitchTables& level = *im.prepared;
    const auto& shadow_limbs = bridge ? bridge->shadow_limbs : level.shadow_limbs;
    const size_t qc = im.geometry.q_count();
    const size_t pc = im.geometry.p_count();
    const size_t qp = im.geometry.qp_count();
    const size_t sc = shadow_limbs.size();
    const size_t k = tail.drop_count;
    const size_t surv = qc - k;
    const size_t c = tail.grow_bits;
    const size_t shrink = tail.shrink_bits;
    gl_device_require(surv != 0,
        "sprout keyswitch: fused tail drops every limb");
    gl_device_require(!(shrink > im.sprout_bits + c),
        "sprout keyswitch: fused shrink exceeds width");

    {
        std::vector<GLPlaneRef> planes;
        for (size_t comp = 0; comp < 2; ++comp)
            for (size_t j = 0; direct(comp) && j < sprout_limbs; ++j) {
                planes.push_back({(comp ? a : b).shadows.u[j], shadow_limbs[j], 0});
                planes.push_back({(comp ? a : b).shadows.v[j], shadow_limbs[j], 1});
            }
        inverse_moddown_sources(im, moddown, k, im.tile_extent, stream, bridge ? 0 : sprout_limbs, std::move(planes));
    }

    gl_device_require(!shrink || k, "sprout keyswitch: a fused shrink needs a dropped limb");
    const auto& constants = rational_rescale_constants(*im.rational_rescale_cache,
        im.tables, im.geometry.q_limbs, level.drop_tables, im.sprout_bits, k, c,
        shrink, &level.p_mod_q);
    const auto& m_mont = constants.m_mont;
    GLSproutModDownArgs ra = sprout_moddown_args(bridge ? static_cast<const GLLevelTables&>(*bridge) : level,
        constants, im.sprout_bits, k, c, shrink,
        {&moddown[0].accumulator, &moddown[1].accumulator},
        {bridge ? nullptr : &moddown[0].accumulator, bridge ? nullptr : &moddown[1].accumulator},
        qp, {&moddown[0].correction, &moddown[1].correction}, {&b, &a});
    ra.odd_input = bridge != nullptr;
    ra.fold = bridge ? bridge->shadow_crt : im.fc;
    ra.fold.shadow_count = static_cast<int>(sprout_limbs);
    for (size_t i = 0; !bridge && i < pc; ++i) ra.phat_mod_sprout[i] = level.phat_mod_sprout[i];
    for (size_t d = 0; d < k; ++d) ra.d_correction_factor[d] = constants.upload.drop_correction_factor[d];
    for (size_t j = 0; j < surv; ++j) {
        ra.finish_m_mont[j] = galois_direct ? gl_host_to_mont_centered(
            1, im.tables.host_mont(im.geometry.q_limbs[j])) : m_mont[j];
    }
    std::vector<GLBConvPtrs> stages(2);
    std::vector<GLModDownEpilogue> epilogues;
    for (int comp = 0; comp < 2; ++comp) {
        const auto& component = comp == 0 ? b : a;
        const auto& accumulator = moddown[comp].accumulator;
        stages[comp] = prepare_bconv_stage(accumulator, qc, pc, moddown[comp].correction);
        stages[comp].extra = static_cast<int>(k + (shrink != 0));
        for (size_t j = 0; direct(comp) && j < sprout_limbs; ++j) {
            ra.direct_sh_u[comp][j] = component.shadows.u[j];
            ra.direct_sh_v[comp][j] = component.shadows.v[j];
        }
        for (size_t j = 0; j < surv; ++j) {
            const uint32_t limb = im.geometry.q_limbs[j];
            const int32_t m = m_mont[j];
            const int32_t add = direct(comp) ? im.tables.smod(limb).one_mont : 0;
            epilogues.push_back({accumulator.u[j], component.units.u[j], m, add});
            epilogues.push_back({accumulator.v[j], component.units.v[j], m, add});
        }
    }
    const GLModUpPlan& survivors = k ? constants.survivor_plan : level.moddown_tables[0]->device_plan();
    const std::array<GLModUpPlan, 2> plans{survivors, survivors};
    std::array<GLTailBConvArgs, 2> tails{};
    for (size_t comp = 0; comp < 2; ++comp) {
        static_cast<GLBConvPtrs&>(tails[comp]) = stages[comp];
        tails[comp].sprout = ra;
        tails[comp].drop_plan = level.moddown_tables[0]->device_plan();
        tails[comp].comp = static_cast<int>(comp);
    }
    launch_ks_bconv_blocked(tails, plans, im.tables.device_limb_tables(), im.elems, stream);
    std::vector<GLPlaneRef> shadows;
    for (size_t comp = 0; comp < 2 && (ra.mask_new >> shrink); ++comp)
        for (size_t j = 0; j < sc; ++j)
            for (size_t part = 0; part < 2; ++part)
                shadows.push_back({part ? (comp ? a : b).shadows.v[j] : (comp ? a : b).shadows.u[j], shadow_limbs[j],
                                   static_cast<uint32_t>(part)});
    gl_device_moddown(stages, level.moddown_tables[k]->device_plan(),
        {im.geometry.q_limbs.begin(), im.geometry.q_limbs.begin() + surv}, epilogues,
        im.tables, im.tile_extent, stream, GLModDownTransform::kConvertedXW, shadows);
}

void small_keyswitch(GLKeyswitchData& im, const GLKeyswitchTerm& term, const GLKeyswitchComponent& b,
                     const GLKeyswitchComponent& a, const GLKeyswitchPlan& plan, cudaStream_t stream) {
    const GLKeyswitchProduct* product = plan.product;
    const GLRescaleTables* bridge = plan.bridge;
    const GLKeyswitchRescaleTail tail = plan.tail ? *plan.tail : GLKeyswitchRescaleTail{};
    const size_t qc = im.geometry.q_count();
    const bool sprout = im.sprout_bits != 0, eval_xw = plan.output == GLDomain::EvalXW, a_add = plan.add_a;
    gl_device_require(!im.big_output_accumulators && (!plan.output_store || (!sprout && eval_xw)) &&
        (!(sprout || bridge) || (plan.input == GLDomain::EvalXW && plan.b_input == GLDomain::EvalXW &&
                                 plan.output != GLDomain::Coeff)) &&
        (!product || (eval_xw && plan.input == GLDomain::EvalXW && a_add && plan.tail)) &&
        (!bridge || (product && !sprout && tail.grow_bits && tail_ok(im, tail) && tail.drop_count)) &&
        (!sprout || term.sprout),
        "gl_device_keyswitch: invalid small keyswitch plan");
    size_t shadows = 0, folded = 0;
    if (sprout) {
        validate_sprout_term(im, term, b, a, product != nullptr, tail);
        if (product) validate_keyswitch_product(*product, qc + im.shadow_count, true);
        const double bits = product ? product->sprout_source_segment_bits : term.source_segment_bits;
        const bool unset = bits == -1.0 && !product;
        const auto source = unset ? std::optional<size_t>(im.shadow_count) : gl_certified_shadow_prefix(im.fc, bits);
        gl_device_require(source.has_value() && (unset || bits >= 0.0) && (!product || tail.drop_count),
            "sprout keyswitch: the source bound exceeds the shadow capacity, or a product lacks a dropping tail");
        folded = *source;
        shadows = plan_sprout_accumulator(im, sprout_keymult_bits(im),
            product ? product->sprout_direct_segment_bits : plan.direct_segment_bits);
        term.sprout->prepare(shadows);
    } else {
        if (product) validate_keyswitch_product(*product, qc, false, bridge ? qc + bridge->shadow_limbs.size() : 0);
        require_term(im, term.units, term.key, im.tables.n() * im.tables.phi(), b.units, a.units);
        gl_device_require(!plan.tail || (tail_ok(im, tail) && (tail.drop_count || product) && eval_xw && a_add),
            "gl_device_keyswitch: invalid fused rescale tail");
    }
    GLScratch workspace(*im.ws, im.scratch_bytes, stream);
    int32_t* base = workspace.data();
    const auto moddown = bind_moddown(im, base, b.units, a.units, a_add);
    // A combined accumulator iff grafted or a tail.
    modup_keymult(im, base, moddown, term.units, term.shadows, *term.key, term.sprout, product, false,
                  sprout || plan.tail, b, a_add ? &a : nullptr, folded, shadows, plan.input, 0, stream);
    if (sprout || bridge)
        return sprout_moddown(im, moddown, b, a, a_add, tail, bridge ? bridge->shadow_limbs.size() : shadows, false,
                              stream, bridge);
    std::vector<GLPlaneRef> x, own;
    auto& b_planes = plan.b_input == GLDomain::EvalXW ? x : own;
    for (size_t j = 0; j < qc; ++j) {
        for (const auto& component : moddown)
            append_transform_pair(x, component.accumulator, j, im.geometry.q_limbs[j]);
        append_transform_pair(b_planes, b.units, j, im.geometry.q_limbs[j]);
        if (a_add) append_transform_pair(b_planes, a.units, j, im.geometry.q_limbs[j]);
    }
    launch_domain(x, GLDomain::EvalXW, plan.output, im.tables, stream, im.tile_extent);
    launch_domain(own, plan.b_input, plan.output, im.tables, stream, im.tile_extent);
    moddown_to_output(im, moddown, tail, plan.output, im.tile_extent, stream, plan.tail != nullptr, false,
                      plan.output_store);
}

}  // namespace cuda_gl
