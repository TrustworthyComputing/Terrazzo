#include "operations/keyswitch/gl_keyswitch_state.hpp"
#include "runtime/gl_device_require.hpp"
#include "operations/bootstrap/gl_device_w_bsgs.hpp"
#include "gl/context/gl_context.hpp"
#include "math/ntt.hpp"
#include "math/modarith.hpp"

#include <bit>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "math/fft.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/core/gl_device_ciphertext_shape.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "operations/core/gl_device_y_tile.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"

namespace cuda_gl {
std::unique_ptr<GLWScalarDiagonals> gl_device_build_w_scalar_diagonals(
    GLDeviceContext& ctx, size_t level, long double scale, bool forward, bool conjugated) {
    gl_device_require(level <= ctx.max_level() && scale > 0.0L,
        "W BSGS scalar diagonals: invalid level/scale");
    const GLKeyswitchGeometry geom = gl_device_w_bsgs_geometry(ctx, level);
    const GLRaderFFTPlan& plan = ctx.host().gl_rader_fft_plan;
    const size_t phi = ctx.phi();
    gl_device_require<std::logic_error>(plan.generator_powers.size() == phi &&
        plan.inverse_generator_powers.size() == phi && plan.primitive_root_powers.size() == phi + 1,
        "W BSGS scalar diagonals: unexpected Rader plan");

    const size_t qp = geom.qp_count();
    const auto& q_splits = ctx.host().bases.q.splits;
    const auto& p_splits = ctx.host().bases.p.splits;
    std::vector<int32_t> diagonals(qp * 2 * phi);
    for (size_t z = 0; z < qp; ++z) {
        const uint32_t table_limb = geom.table_limb(z), key_limb = geom.key_limb(z);
        const GLSplitModulusInfo* split = nullptr;
        if (key_limb < q_splits.size()) {
            split = &q_splits[key_limb];
        } else {
            const size_t p_index = key_limb - q_splits.size();
            gl_device_require<std::logic_error>(p_index < p_splits.size(),
                "W BSGS scalar diagonals: QP limb has no split basis");
            split = &p_splits[p_index];
        }
        const GLHostMont& mont = ctx.tables().host_mont(table_limb);
        for (size_t step = 0; step < phi; ++step) {
            std::complex<double> scalar;
            if (forward) {
                scalar = plan.primitive_root_powers[
                    plan.inverse_generator_powers[step]];
            } else {
                scalar =
                    (std::conj(plan.primitive_root_powers[
                         plan.generator_powers[step]]) -
                     std::complex<double>(1.0, 0.0)) /
                    static_cast<double>(plan.p);
            }
            const int64_t real = std::llround(
                static_cast<long double>(scalar.real()) * scale);
            const int64_t imag = std::llround(
                static_cast<long double>(scalar.imag()) * scale);
            const auto uv = signed_to_split({real, imag}, *split);
            diagonals[(z * 2 + 0) * phi + step] =
                gl_host_to_mont_centered(conjugated ? uv.second : uv.first, mont);
            diagonals[(z * 2 + 1) * phi + step] =
                gl_host_to_mont_centered(conjugated ? uv.first : uv.second, mont);
        }
    }
    return std::make_unique<GLWScalarDiagonals>(geom, std::move(diagonals));
}

void gl_device_run_w_bsgs(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& ciphertext,
    size_t y_extent,
    const GLWScalarDiagonals& diagonals,
    const GLKeyswitchRescaleTail* fused_tail,
    GLDomain output, bool input_eval_xw) {
    const size_t level = ciphertext.level, ct_extent = ciphertext_extent(ciphertext);
    const GLWRotationKeys& key = ctx.w_rotation_keys();
    const size_t baby = ctx.desc().bootstrap_w_bsgs_baby_step_count;
    gl_device_require(y_extent != 0 && level <= ctx.max_level() && ct_extent && ct_extent % y_extent == 0,
        "W BSGS stage: incompatible ciphertext geometry");
    // The ModUp and baby kernel run on tiles twice as wide, so the two Y pairs of one (w, x) share key lines in L2.
    const size_t baby_extent = std::min(ct_extent, 2 * y_extent);
    GLKeyswitchData& driver = ctx.keyswitch_at(level, y_extent, 0, false, true);
    GLKeyswitchData& baby_driver = ctx.keyswitch_at(level, baby_extent, 0, false, true);
    const size_t operation_workspace =
        hoisted_keyswitch_workspace_bytes(baby_driver, driver, baby, key);
    GLScratch operation_memory(ctx.scratch(), operation_workspace);

    const size_t limbs = level + 1;
    const size_t qp = driver.geometry.qp_count();
    const size_t n = ctx.n();
    const size_t phi = ctx.phi();
    const size_t plane_elems = baby_driver.elems;
    gl_device_require(limbs == driver.geometry.q_count(),
        "W BSGS stage: Q workspace geometry disagrees with level");
    int32_t* const base = operation_memory.data();
    int32_t* extra = base + std::max(baby_driver.scratch_bytes, driver.scratch_bytes) / sizeof(int32_t);
    size_t next_plane = 0;
    const auto take = [&] {
        GLMutablePlanePairs planes(qp);
        for (size_t z = 0; z < qp; ++z, next_plane += 2)
            planes.push_back(extra + next_plane * plane_elems, extra + (next_plane + 1) * plane_elems);
        return planes;
    };
    const GLMutablePlanePairs final_b_planes = take(), final_a_planes = take();
    GLWBsgsScratch scratch;
    for (size_t giant = 0; giant < phi / baby - 1; ++giant) scratch[giant] = take();
    gl_device_require(std::max(baby_driver.scratch_bytes, driver.scratch_bytes) +
        next_plane * plane_elems * sizeof(int32_t) == operation_workspace,
        "W BSGS stage: scratch layout disagrees with its lease");

    const size_t slice_elems = n * phi;
    const GLWBsgsOperands operands{
        gl_device_read_only(gl_device_mutable_plane_pairs(*ciphertext.comps[1], limbs)),
        gl_device_read_only(gl_device_mutable_plane_pairs(*ciphertext.comps[0], limbs)),
        gl_device_mutable_plane_pairs(*ciphertext.comps[0], limbs),
        gl_device_mutable_plane_pairs(*ciphertext.comps[1], limbs),
        final_b_planes, final_a_planes};
    const auto sub_scratch = [&](size_t words) {
        GLWBsgsScratch view;
        for (size_t giant = 0; giant < view.size(); ++giant) view[giant] = scratch[giant].offset(words);
        return view;
    };
    for (size_t tile = 0; tile < ct_extent; tile += baby_extent) {
        const size_t offset = tile * slice_elems;
        hoisted_baby(baby_driver, base, {operands.a.offset(offset), operands.b.offset(offset),
            operands.out_b.offset(offset), operands.out_a.offset(offset), final_b_planes, final_a_planes},
            fused_tail != nullptr && !input_eval_xw, key, diagonals, scratch);
        for (size_t sub = 0; sub < baby_extent; sub += y_extent) {
            const size_t words = sub * slice_elems;
            hoisted_giants(driver, base, {{}, {}, operands.out_b.offset(offset + words),
                operands.out_a.offset(offset + words), final_b_planes.offset(words), final_a_planes.offset(words)},
                key, sub_scratch(words), fused_tail, output);
        }
    }
}

}  // namespace cuda_gl
