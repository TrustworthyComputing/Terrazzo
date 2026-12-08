// The big keyswitch: Y-mixing keys, terms accumulated in QP.
#include "operations/keyswitch/gl_keyswitch_driver.hpp"
#include "operations/keyswitch/gl_device_keyswitch.hpp"

#include <optional>

namespace cuda_gl {

// Galois split of J. H. Park's CCMM keyswitch (Alg. 2): n^-1-normalized diagonals before ModUp, one shared ModDown.
void big_keyswitch(
    GLKeyswitchData& im, const std::vector<GLKeyswitchTerm>& terms,
    const GLKeyswitchComponent& outputs_b, const GLKeyswitchComponent& outputs_a,
    const GLKeyswitchPlan& plan, cudaStream_t stream, int32_t* base, size_t bits,
    const GLKeyswitchComponent* direct_b, const GLKeyswitchComponent* direct_a) {
    const GLRescaleTables* bridge = plan.bridge;
    const size_t qc = im.geometry.q_count(), qp = im.geometry.qp_count();
    const size_t n = im.tables.n(), slice = n * im.tables.phi();
    gl_device_require(im.galois && !im.sprout_bits && !terms.empty() && im.tile_extent == n,
        "gl_device_keyswitch: big terms switch full planes by the Galois split");
    for (const auto& term : terms) require_term(im, term.units, term.key, n * slice, outputs_b.units, outputs_a.units);
    std::optional<GLScratch> workspace;
    if (!base) base = workspace.emplace(*im.ws, im.scratch_bytes, stream).data();
    GLKeyswitchData& tile = *im.galois;
    const size_t extent = tile.tile_extent;
    const bool a_add = plan.add_a;
    int32_t* tile_base = base + im.acc_planes * im.elems;
    gl_device_require(!plan.transpose || (terms.size() == 1 && !a_add &&
        std::equal(terms[0].units.u.begin(), terms[0].units.u.end(), outputs_a.units.u.begin())),
        "gl_device_keyswitch: a Galois split transpose switches its a output");
    for (const auto& term : terms)
        gl_device_require(term.key->seeded(), "gl_device_keyswitch: the Galois split needs Galois diagonal keys");
    const auto gather = [&](const auto& pairs) {
        const auto u = [&](size_t z) { return const_cast<int32_t*>(pairs.u[z]); };
        const auto v = [&](size_t z) { return const_cast<int32_t*>(pairs.v[z]); };
        GLNTTLaunch launch{.stream = stream};
        for (size_t z = 0; z < qc; ++z)
            for (uint32_t part = 0; part < 2; ++part)
                launch.planes.push_back({part ? v(z) : u(z), im.geometry.q_limbs[z], part});
        launch.diagonals = im.diagonals;
        if (plan.transpose) return gl_device_galois_transpose(launch, im.tables,
            plan.input == GLDomain::EvalXYW ? 2 : plan.input == GLDomain::EvalXW ? 1 : 0, true,
            {base, im.scratch_bytes / sizeof(int32_t)});
        gl_device_ntt(launch, im.tables, GLAxis::Y, n);
    };
    for (const auto& term : terms)
        if (!plan.transpose) gather(term.units);
    if (!bridge) {
        gather(outputs_b.units);
        if (a_add || plan.transpose) gather(outputs_a.units);
    }

    GLModDownOperands full{};
    std::vector<GLPlaneRef> y_planes;
    for (size_t comp = 0; comp < 2; ++comp) {
        const auto& output = (comp ? outputs_a : outputs_b).units;
        full[comp].output = output;
        for (size_t z = 0; z < qp; ++z) {
            if (z < qc) full[comp].accumulator.push_back(output.u[z], output.v[z]);
            else full[comp].accumulator.push_back(acc(im, base, 2 * comp, z), acc(im, base, 2 * comp + 1, z));
            append_transform_pair(y_planes, full[comp].accumulator, z, im.geometry.table_limb(z));
        }
        for (size_t j = 0; j < qc; ++j)
            full[comp].correction.push_back(conv(tile, tile_base, 2 * comp, j), conv(tile, tile_base, 2 * comp + 1, j));
    }
    const auto at = [&](size_t first) {
        GLModDownOperands ops = full;
        for (auto& component : ops) {
            component.accumulator = component.accumulator.offset(first * slice);
            component.output = component.output.offset(first * slice);
        }
        return ops;
    };
    for (size_t k = 0; k < n; k += extent) {
        const auto ops = at(k);
        const auto a_direct = outputs_a.offset(k * slice);
        for (size_t t = 0; t < terms.size(); ++t)
            modup_keymult(tile, tile_base, ops, terms[t].units.offset(k * slice), {},
                          GaloisTileKey{*terms[t].key, k * slice}, nullptr, nullptr, t != 0, !bridge && t == 0,
                          outputs_b.offset(k * slice), !bridge && a_add ? &a_direct : nullptr, 0, 0,
                          GLDomain::EvalXW, 0, stream);
    }
    gl_device_ntt({.planes = y_planes, .dir = GLNTTDirection::kInverse, .stream = stream, .diagonals = im.diagonals},
                  im.tables, GLAxis::Y, n);
    for (size_t first = 0; first < n; first += extent) {
        const auto ops = at(first);
        if (bridge) {
            sprout_moddown(tile, ops, direct_b->offset(first * slice), direct_a->offset(first * slice), a_add,
                           {.drop_count = 1, .grow_bits = bits}, bridge->shadow_limbs.size(), true, stream, bridge);
            continue;
        }
        moddown_to_output(tile, ops, {}, plan.output, extent, stream);
    }
}

void gl_device_stc_ghs_transpose(GLDeviceContext& ctx, GLDeviceCiphertext& ct) {
    gl_device_require(ct.level + 1 == ctx.params().stc_transpose_q_count && !ct.sprout_bits && !ct.side_limb_count,
        "StC GHS: invalid input basis");
    const auto b = gl_device_keyswitch_component(ct, 0), a = gl_device_keyswitch_component(ct, 1);
    const auto& key = ctx.bootstrap_transpose_key(false);
    big_keyswitch(ctx.bootstrap_transpose_driver(false), {{gl_device_read_only(a.units), {}, &key}}, b, a,
        {.output = GLDomain::EvalW, .input = GLDomain::EvalW, .transpose = true});
}

// The sparse Galois key encrypts P/128 times the source secret, so a's gather omits normalization; Y reconstruction
// cancels the 1/128.
void gl_device_cts_aks_transpose(GLDeviceContext& ctx, GLDeviceCiphertext& ct) {
    auto& driver = ctx.bootstrap_transpose_driver(true);
    const auto& key = ctx.bootstrap_transpose_key(true);
    const auto& geom = driver.geometry;
    const size_t qc = geom.q_count(), qp = geom.qp_count(), n = ctx.n();
    gl_device_require(ct.comps.size() == 2 && ct.level == ctx.max_level() &&
        ct.side_limb_count == geom.p_count() && driver.diagonals,
        "CtS AKS requires the bounded QP output of integer CtS-X");
    std::vector<GLPlaneRef> reconstruction;
    GLScratch workspace(ctx.scratch(), driver.scratch_bytes);
    for (size_t comp = 0; comp < 2; ++comp) {
        GLNTTLaunch gather{.diagonals = driver.diagonals};
        for (size_t z = 0; z < (comp ? qp : qc); ++z)
            for (uint32_t part = 0; part < 2; ++part)
                gather.planes.push_back({ct.comps[comp]->plane(z, part), geom.table_limb(z), part});
        gl_device_galois_transpose(gather, ctx.tables(), 0, comp == 0,
                                   {workspace.data(), driver.scratch_bytes / sizeof(int32_t)});
        for (size_t z = 0; z < qp; ++z)
            for (uint32_t part = 0; part < 2; ++part)
                reconstruction.push_back({ct.comps[comp]->plane(z, part), geom.table_limb(z), part});
    }
    std::vector<GLKeyMultTarget> targets;
    for (size_t z = 0; z < qp; ++z)
        for (size_t part = 0; part < 2; ++part) {
            auto& target = targets.emplace_back();
            target.out_b = ct.comps[0]->plane(z, part);
            target.out_a = ct.comps[1]->plane(z, part);
            target.limb = geom.table_limb(z);
            target.digits[0].plane = target.out_a;
            target.digits[0].key_b = key.plane(0, z, 0, part);
            target.seed_elem[0] = key.seed_element(0, z, part);
            if (z < qc) {
                target.direct.l0 = target.out_b;
                target.direct.p_mont = driver.prepared->p_mont_q[z];
            }
        }
    const auto seed = keyswitch_seed_args(key);
    gl_device_keymult_launch(targets, 1, ctx.tables().device_limb_tables(), n, ctx.phi(), n, nullptr, ~uint32_t{0}, &seed);
    gl_device_ntt({.planes = reconstruction, .dir = GLNTTDirection::kInverse, .diagonals = driver.diagonals},
        ctx.tables(), GLAxis::Y, n);
    for (size_t first = 0; first < n; first += driver.tile_extent) {
        GLModDownOperands ops{};
        for (size_t comp = 0; comp < 2; ++comp) {
            for (size_t z = 0; z < qp; ++z) {
                auto* u = ct.comps[comp]->plane(z, 0) + first * n * ctx.phi();
                auto* v = ct.comps[comp]->plane(z, 1) + first * n * ctx.phi();
                ops[comp].accumulator.push_back(u, v);
                if (z < qc) {
                    ops[comp].output.push_back(u, v);
                    ops[comp].correction.push_back(conv(driver, workspace.data(), 2 * comp, z),
                        conv(driver, workspace.data(), 2 * comp + 1, z));
                }
            }
        }
        moddown_to_output(driver, ops, {}, GLDomain::EvalW, driver.tile_extent, nullptr);
    }
    for (auto& component : ct.comps) component->truncate_limb_count(qc);
    ct.side_limb_count = 0;
    ct.side_base_slot = 0;
}

// Reuses a spent Q prime t as an odd working limb.
size_t gl_device_prepare_grafted_galois(GLDeviceContext& ctx, size_t level, size_t bits, bool pair) {
    gl_device_require(bits && level < ctx.max_level(), "Galois graft: a borrowed Q prime is required");
    (void)ctx.conj_transpose_key(level + 1);
    if (pair) (void)ctx.ctct_matmul_key(level + 1);
    auto& driver = ctx.keyswitch_at(level + 1, ctx.n(), 0, true);
    auto& rt = ctx.rescale_tables_at(level + 1);
    (void)rational_rescale_constants(*rt.rational_rescale_cache, ctx.tables(), rt.q_limbs, rt.drop_tables,
                                    bits, 0, 0);
    (void)rational_rescale_constants(*driver.rational_rescale_cache, ctx.tables(), driver.geometry.q_limbs,
                                    driver.prepared->drop_tables, 0, 1, bits, 0, &driver.prepared->p_mod_q);
    const size_t prefix = std::max(driver.scratch_bytes,
        gl_device_rescale_scratch_bytes(ctx, level + 1,
            std::min(ctx.n(), 2 * gl_device_keyswitch_tile(ctx, level + 1, bits)), 1));
    const size_t words = ctx.n() * ctx.n() * ctx.phi();
    return prefix + (pair ? 2 * (level + 2) + 4 : 4) * words * sizeof(int32_t);
}

void gl_device_grafted_galois(GLDeviceContext& ctx, size_t level, size_t bits,
    std::span<const GLKeyswitchInput> terms, const GLKeyswitchComponent& b,
    const GLKeyswitchComponent& a, bool add_a) {
    gl_device_require(terms.size() == (add_a ? 2 : 1), "Galois graft: expected K1 or K1+K2");
    auto& driver = ctx.keyswitch_at(level + 1, ctx.n(), 0, true);
    auto& rt = ctx.rescale_tables_at(level + 1);
    const size_t qc = level + 2, words = ctx.n() * ctx.n() * ctx.phi();
    const size_t bytes = gl_device_prepare_grafted_galois(ctx, level, bits, add_a);
    GLScratch workspace(ctx.scratch(), bytes);
    int32_t* extra = workspace.data() + bytes / sizeof(int32_t) - (add_a ? 2 * qc + 4 : 4) * words;
    std::vector<GLKeyswitchTerm> inputs;
    GLKeyswitchComponent acc_b, acc_a;
    for (const auto& term : terms) {
        GLKeyswitchComponent source{term.units, term.shadows};
        source.units.push_back(extra, extra + words);
        gl_device_zero_planes({extra, extra + words}, words);
        extra += 2 * words;
        gl_device_rational_rescale(ctx, level + 1, bits, 0, 0, bits, {source}, ctx.n(),
                                   ctx.q_moduli()[level + 1], 1, nullptr);
        if (inputs.empty()) acc_b.units = source.units;
        const auto& key = term.key.kind == GLKeyswitchKind::Matmul
            ? ctx.ctct_matmul_key(level + 1) : ctx.conj_transpose_key(level + 1);
        inputs.push_back({gl_device_read_only(source.units), {}, &key});
    }
    for (size_t j = 0; j < qc; ++j) {
        if (!add_a && j + 1 < qc) acc_a.units.push_back(a.units.u[j], a.units.v[j]);
        else { acc_a.units.push_back(extra, extra + words); extra += 2 * words; }
    }
    big_keyswitch(driver, inputs, acc_b, acc_a, {.add_a = add_a, .bridge = &rt}, nullptr, workspace.data(), bits, &b, &a);
}

}  // namespace cuda_gl
