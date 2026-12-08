// Hoisted keyswitch: one ModUp shared by the W BSGS baby rotations, then the giants' terms and one final ModDown.
#include "operations/keyswitch/gl_keyswitch_driver.hpp"

namespace cuda_gl {

void hoisted_baby(GLKeyswitchData& im, int32_t* base, const GLWBsgsOperands& operands, bool source_eval_w,
                  const GLWRotationKeys& key, const GLWScalarDiagonals& diagonals,
                  const GLWBsgsScratch& scratch, cudaStream_t stream) {
    const size_t qc = im.geometry.q_count();
    const size_t qp = im.geometry.qp_count();
    const size_t digits = im.geometry.digit_count();
    const size_t extent = im.tile_extent;
    const size_t phi = im.tables.phi(), nonzero_giants = phi / key.baby_step_count() - 1;
    gl_device_require(im.limb_batches == 1 && key.digit_count() >= digits && key.qp_count() >= qp &&
        diagonals.qp_count() == qp, "W BSGS: invalid tile configuration");
    for (const auto* pair : {&operands.a, &operands.b})
        gl_device_require(pair->paired() && pair->size() == qc, "W BSGS: invalid input planes");
    for (const auto* pair : {&operands.out_b, &operands.out_a})
        gl_device_require(pair->paired() && pair->size() == qc, "W BSGS: invalid output planes");
    for (const auto* pair : {&operands.final_b, &operands.final_a})
        gl_device_require(pair->paired() && pair->size() == qp, "W BSGS: invalid final planes");
    for (size_t giant = 0; giant < nonzero_giants; ++giant)
        gl_device_require(scratch[giant].paired() && scratch[giant].size() == qp,
            "W BSGS: invalid giant scratch");

    {
        const auto& source = operands.a;
        GLKeyswitchSources sources;
        std::vector<GLPlaneRef> own;
        for (size_t d = 0; d < digits; ++d) {
            for (size_t i = 0; i < im.geometry.digits[d].size(); ++i) {
                const uint32_t pos = im.geometry.digits[d][i];
                sources.add(src(im, base, d, 0, i), src(im, base, d, 1, i),
                            im.geometry.q_limbs[pos], source.u[pos], source.v[pos]);
                own.push_back({dig(im, base, d, 0, pos), im.geometry.q_limbs[pos], 0, source.u[pos]});
                own.push_back({dig(im, base, d, 1, pos), im.geometry.q_limbs[pos], 1, source.v[pos]});
            }
        }
        sources.to_coeff(im.tables, extent, source_eval_w, stream);
        if (source_eval_w) launch_axis(false, GLNTTDirection::kForward, own, im.tables, stream, extent);
        modup_limb_batch(im, base, 0, [&](size_t d, size_t part, size_t i) {
            return src(im, base, d, part, i);
        }, stream);
    }
    std::vector<size_t> owner_digit(qc, digits);
    for (size_t d = 0; d < digits; ++d) {
        for (uint32_t pos : im.geometry.digits[d]) owner_digit[pos] = d;
    }

    std::vector<GLWBsgsTarget> targets;
    for (size_t z = 0; z < qp; ++z) {
        const uint32_t storage_pos = static_cast<uint32_t>(
            key.position_for_table_limb(im.geometry.key_limb(z)));
        for (size_t part = 0; part < 2; ++part) {
            GLWBsgsTarget& target = targets.emplace_back();
            for (size_t d = 0; d < digits; ++d) {
                const bool own = z < qc && owner_digit[z] == d;
                target.digit[d] = own && !source_eval_w
                    ? (part == 0 ? operands.a.u[z] : operands.a.v[z])
                    : dig(im, base, d, part, z);
            }
            if (z < qc) {
                target.own_b = part == 0 ? operands.b.u[z] : operands.b.v[z];
                target.own_a = source_eval_w
                    ? dig(im, base, owner_digit[z], part, z)
                    : (part == 0 ? operands.a.u[z] : operands.a.v[z]);
                target.p_mont = im.prepared->p_mont_q[z];
            }
            target.limb = im.geometry.table_limb(z);
            target.storage_pos = storage_pos;
            target.part = static_cast<uint32_t>(part);
            target.final_b = part == 0 ? operands.final_b.u[z] : operands.final_b.v[z];
            target.final_a = part == 0 ? operands.final_a.u[z] : operands.final_a.v[z];
            for (size_t giant = 0; giant < nonzero_giants; ++giant)
                target.giant_a[giant] = part == 0 ? scratch[giant].u[z] : scratch[giant].v[z];
            target.diagonals = diagonals.device_data() + (z * 2 + part) * phi;
        }
    }
    launch_w_bsgs(targets.data(), targets.size(), key.view(), im.tables.device_limb_tables(), digits, extent, stream,
                  im.tables.n(), phi);
}

void hoisted_giants(GLKeyswitchData& im, int32_t* base, const GLWBsgsOperands& operands,
                    const GLWRotationKeys& key, const GLWBsgsScratch& scratch,
                    const GLKeyswitchRescaleTail* fused_tail, GLDomain output, cudaStream_t stream) {
    const size_t qc = im.geometry.q_count();
    const size_t qp = im.geometry.qp_count();
    const size_t extent = im.tile_extent;
    const size_t baby = key.baby_step_count();
    const size_t giant_count = im.tables.phi() / baby;
    const size_t nonzero_giants = giant_count - 1;
    gl_device_require(fused_tail == nullptr || tail_ok(im, *fused_tail), "W BSGS full fused BSGS: invalid final rescale tail");
    gl_device_require(fused_tail == nullptr || output == GLDomain::EvalXW,
        "W BSGS: a fused rescale tail leaves EvalXW");
    GLModDownOperands final_moddown{};
    for (size_t comp = 0; comp < 2; ++comp) {
        auto& component = final_moddown[comp];
        component.accumulator = comp == 0 ? operands.final_b : operands.final_a;
        component.output = comp == 0 ? operands.out_b : operands.out_a;
        for (size_t z = 0; z < qc; ++z)
            component.correction.push_back(conv(im, base, 2 * comp, z),
                                           conv(im, base, 2 * comp + 1, z));
    }

    const auto moddown_a_pair = [&](size_t first, size_t second) {
        std::vector<GLModDownComponent> pair;
        std::vector<GLPlaneRef> inverse;
        for (size_t giant = first; giant <= second; ++giant) {
            const GLMutablePlanePairs& planes = scratch[giant];
            for (size_t z = 0; z < qp; ++z)
                append_transform_pair(inverse, planes, z, im.geometry.table_limb(z));
            pair.push_back({planes, final_moddown[pair.size()].correction, planes, false});
        }
        launch_inverse_wx(inverse, im.tables, stream, extent);
        joint_moddown_rescale(im, pair, {}, GLModDownTransform::kNone, extent, false, false, stream);
    };

    const auto run_term = [&](const GLConstPlanePairs& source, size_t source_w_step,
                              bool finish_tail) {
        modup_keymult(im, base, final_moddown, source, {}, WRotationKey{key, source_w_step, im.geometry},
            nullptr, nullptr, true, false, {}, nullptr, 0, 0, GLDomain::Coeff,
            static_cast<uint32_t>(source_w_step), stream);
        if (!finish_tail) return;
        gl_device_require<std::logic_error>(fused_tail != nullptr,
            "W BSGS full B16: FinalTail requested without a tail");
        moddown_to_output(im, final_moddown, *fused_tail, GLDomain::EvalXW, extent, stream);
    };

    for (size_t first = 0; first < nonzero_giants; first += 2) {
        const size_t second = std::min(first + 1, nonzero_giants - 1);
        moddown_a_pair(first, second);
        for (size_t giant = first; giant <= second; ++giant) {
            const auto& planes = scratch[giant];
            const GLConstPlanePairs giant_a{{planes.u.begin(), planes.u.begin() + qc},
                                            {planes.v.begin(), planes.v.begin() + qc}};
            run_term(giant_a, (giant + 1) * baby,
                     giant + 2 == giant_count && fused_tail != nullptr);
        }
    }

    if (fused_tail != nullptr) {
        return;
    }

    moddown_to_output(im, final_moddown, {}, output, extent, stream);
}

}  // namespace cuda_gl
