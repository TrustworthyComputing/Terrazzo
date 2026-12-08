#include "operations/bootstrap/gl_device_evalmod_bootstrap_api.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "operations/bootstrap/gl_device_w_bsgs.hpp"
#include "operations/arith/gl_device_transform_internal.hpp"
#include "operations/core/gl_device_ciphertext_shape.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "runtime/cuda_check.cuh"

namespace cuda_gl {

namespace {

std::array<cudaEvent_t, 6>& stage_events() {
    thread_local struct Events {
        std::array<cudaEvent_t, 6> e{};
        Events() { for (auto& event : e) GL_CUDA_CHECK(cudaEventCreate(&event)); }
        ~Events() { for (auto event : e) cudaEventDestroy(event); }
    } events;
    return events.e;
}

// A capture orders a plain event record; an external one is a graph node, so captured stages still time.
void record(cudaEvent_t event) {
    cudaStreamCaptureStatus status;
    GL_CUDA_CHECK(cudaStreamIsCapturing(cudaStreamPerThread, &status));
    GL_CUDA_CHECK(status == cudaStreamCaptureStatusActive
                      ? cudaEventRecordWithFlags(event, cudaStreamPerThread, cudaEventRecordExternal)
                      : cudaEventRecord(event, cudaStreamPerThread));
}

void validate(const GLBootstrapTransform& transform, const GLDeviceCiphertext& ct) {
    gl_device_require(ct.comp_count() == 2 && ct.level == transform.level && ct.sprout_bits == 0 &&
        ct.sprout_limb_count == 0 && ct.side_limb_count == 0,
        "bootstrap expects a two-component sprout-free ciphertext without side limbs at the transform level");
}

void run_stc_w(GLDeviceContext& ctx, const GLBootstrapTransform& m,
               GLDeviceCiphertext& ct, size_t y_extent, GLDomain output = GLDomain::EvalXW) {
    gl_device_run_w_bsgs(ctx, ct, y_extent, *m.w_scalar_diagonals, nullptr, output);
    gl_device_bootstrap_w_scale(ctx, ct, m.w_scale);
}

void stc_w_slice_inplace(GLDeviceContext& ctx, const GLBootstrapTransform& m, GLDeviceCiphertext& slice) {
    gl_device_require_state(slice, GLDomain::EvalXW,
                            GLMessageEncodingState::xw(),
                            "StC tile W input");
    gl_device_require(ciphertext_extent(slice) == 1, "StC tile W requires K1 input");
    if (slice.level < m.level) gl_device_lift_sprout_inplace(ctx, slice);
    validate(m, slice);
    run_stc_w(ctx, m, slice, /*y_extent=*/1);
}

void stc_inplace(GLDeviceContext& ctx, const GLBootstrapTransform& m, GLDeviceCiphertext& ct, bool input_eval_xw) {
    validate(m, ct);
    if (!input_eval_xw) gl_device_transform_poly(ctx, ct, GLAxis::Y, GLNTTDirection::kInverse);
    // From the W transform on, StC stays in EvalW.
    run_stc_w(ctx, m, ct, m.y_extent, GLDomain::EvalW);
    gl_device_stc_ghs_transpose(ctx, ct);
    gl_device_matmul_gemm_coeff_inplace(ctx, ct, m.x_op);
    ct.set_state(GLDomain::EvalW, ct.message_state);
    gl_device_rescale_inplace(ctx, ct, {ct.level - m.drop_count});
}

void cts_w_rescale(GLDeviceContext& ctx, const GLBootstrapTransform& m, GLDeviceCiphertext& ct, size_t y_extent,
                   const GLWScalarDiagonals& diagonals, bool input_eval_xw) {
    const GLKeyswitchRescaleTail tail{m.drop_count, /*factor=*/1};
    gl_device_run_w_bsgs(ctx, ct, y_extent, diagonals, &tail, GLDomain::EvalXW, input_eval_xw);
    gl_device_bootstrap_w_scale(ctx, ct, m.w_scale, m.drop_count);
}

void cts_inplace(GLDeviceContext& ctx, const GLBootstrapTransform& m, GLDeviceCiphertext& ct) {
    gl_device_cts_aks_transpose(ctx, ct);
    validate(m, ct);
    gl_device_transform_poly(ctx, ct, GLAxis::X, GLNTTDirection::kForward, /*component=*/0);
    cts_w_rescale(ctx, m, ct, m.y_extent, *m.w_scalar_diagonals, false);
}

}  // namespace

std::array<float, 5> gl_device_bootstrap_stage_ms() {
    const auto& events = stage_events();
    GL_CUDA_CHECK(cudaEventSynchronize(events[5]));
    std::array<float, 5> ms{};
    for (size_t i = 0; i < 5; ++i)
        GL_CUDA_CHECK(cudaEventElapsedTime(&ms[i], events[i], events[i + 1]));
    return ms;
}

void gl_device_evalmod_bootstrap(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLEvalModRequest& r) {
    gl_device_require(std::isfinite(r.bound) && r.bound > 0.0,
            "EvalMod bootstrap: the input bound must be finite and positive");
    gl_device_require(!r.slice || (r.xw && ctx.params().slice_x_p_count),
        "CUDA slice bootstrap requires GLRequirements::slice_bootstrap at context construction");
    if (r.xw) gl_device_require_state(ct, GLDomain::EvalXW, ct.message_state, "gl_device_evalmod_bootstrap");
    else gl_device_require_state(ct, GLDomain::EvalXYW, GLMessageEncodingState::xyw(), "gl_device_evalmod_bootstrap");
    const GLBootstrapMaterial& m = gl_device_bootstrap_material(ctx);
    const auto& stage = stage_events();
    record(stage[0]);
    gl_device_require(ct.side_limb_count == 0, "EvalMod input still carries side limbs");
    if (r.slice) {
        gl_device_require(ct.comps[0]->y_extent() == 1 && m.stc.slice_x,
            "EvalMod slice bootstrap requires K1 input and prepared X transforms");
        stc_w_slice_inplace(ctx, m.stc, ct);
        gl_device_slice_x_inplace(ctx, ct, *m.stc.slice_x, false);
        gl_device_rescale_inplace(ctx, ct, {ct.level - m.stc.drop_count});
        gl_device_transform_poly(ctx, ct, GLAxis::X, GLNTTDirection::kInverse);
        ct.set_state(GLDomain::EvalW, ct.message_state);
    } else stc_inplace(ctx, m.stc, ct, r.xw);
    record(stage[1]);
    gl_device_require(ct.level + 1 == ctx.d2s_q_units(),
            "EvalMod StC must leave the entry switch's Q basis "
            "(d2s_q_units() units)");
    // ScaleDown + dense-to-sparse.
    const long double q_entry = m.q_entry;
    const long double headroom = q_entry / ct.scale / m.message_ratio;
    if (headroom / r.bound < 0.5L)
        throw std::invalid_argument(
            "EvalMod ScaleDown: the input bound " + std::to_string(r.bound) +
            " exceeds the headroom q_entry / (scale * message ratio) = " +
            std::to_string(static_cast<double>(headroom)));
    const long double entry_scalar = std::round(headroom / r.bound);
    gl_device_require(entry_scalar < 0x1p64L, "EvalMod ScaleDown scalar is invalid");
    gl_device_multiply_integer_scalar_eval_xw_inplace(ctx, ct, static_cast<uint64_t>(entry_scalar),
                                                      ct.scale * entry_scalar);
    const long double realized_ratio = q_entry / ct.scale;
    gl_device_dense_to_sparse_eval_w_to_coeff_inplace(ctx, ct);
    if (ct.state_known) ct.set_state(GLDomain::Coeff, ct.message_state);
    record(stage[2]);

    GLChainScope chain(ctx, r.output_level);
    const GLBootstrapMaterial& lm = r.output_level ? gl_device_bootstrap_material(ctx) : m;
    GLDeviceCiphertext raised;
    // ModRaise + CtS-X.
    if (r.slice) gl_device_modraise_slice(ctx, raised, ct, *lm.cts.slice_x);
    else gl_device_modraise_ctsx_consume(ctx, raised, ct, lm.target_level, lm.cts.cts_x);
    record(stage[3]);
    raised.scale = lm.mod1_scale / lm.message_ratio;
    raised.exact_scale = GLExactScale{};
    ct = GLDeviceCiphertext{};

    if (r.slice) {
        gl_device_slice_x_inplace(ctx, raised, *lm.cts.slice_x, true);
        cts_w_rescale(ctx, lm.cts, raised, 1, *lm.cts.slice_w, true);
    } else cts_inplace(ctx, lm.cts, raised);
    record(stage[4]);

    gl_device_require(raised.side_limb_count == 0 && (!r.slice || raised.comps[0]->y_extent() == 1),
            "EvalMod: CtS output still carries side limbs");
    const double part_output_scaling = static_cast<double>(
        realized_ratio * lm.real_output_bound / lm.mod1.q_diff /
        (r.normalized ? r.bound : 1.0));
    gl_device_mod1_evaluate_complex_k1_eval_xw_inplace(
        ctx, raised, lm.mod1, part_output_scaling, lm.mod1_plan, r.real, r.imag, r.slice);
    record(stage[5]);
    gl_device_require(raised.level == lm.layout.circuit_output_level,
            "EvalMod output level mismatch");
    for (GLDeviceCiphertext* out : {&raised, r.imag}) {
        if (!out) continue;
        if (lm.layout.landing_level) {
            gl_device_rescale_inplace(ctx, *out, {out->level - 1, uint8_t(out->sprout_bits + lm.landing_sprout_bits)});
            gl_device_require(out->level == lm.layout.landing_level, "EvalMod landing level mismatch");
        }
        out->relabel(lm.output_scale);
    }
    ct = std::move(raised);
    ct.set_state(GLDomain::EvalXW, r.xw ? GLMessageEncodingState::xw() : GLMessageEncodingState::xyw());
    if (r.imag) r.imag->set_state(GLDomain::EvalXW, GLMessageEncodingState::xw());
}

}  // namespace cuda_gl
