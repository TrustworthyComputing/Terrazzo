#include "runtime/gl_device_require.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "runtime/cuda_check.cuh"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "runtime/gl_device_batch.cuh"
#include "operations/arith/gl_device_transform_internal.hpp"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include "runtime/gl_device_ciphertext.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/keyswitch/gl_device_keyswitch.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {

const uint32_t* GLDeviceContext::tau_tables() {
    if (!impl_->tau_w_src) {
        require_preparing("transpose tables");
        // -1 = g^(phi / 2): negating W shifts its generator index by phi / 2.
        std::vector<uint32_t> host(phi());
        for (size_t w = 0; w < host.size(); ++w)
            host[w] = static_cast<uint32_t>((w + phi() / 2) % phi());
        impl_->tau_w_src = gl_device_upload(host.data(), host.size() * sizeof(uint32_t));
    }
    return static_cast<const uint32_t*>(impl_->tau_w_src.get());
}

void gl_device_conj_transpose_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct) {
    gl_device_require(ct.comps.size() == 2,
        "gl_device_conj_transpose: expected a 2-component ciphertext");
    gl_device_require(ct.level <= ctx.max_level(),
        "gl_device_conj_transpose: level above max_level()");
    gl_device_require((ct.sprout_bits == 0 && ct.sprout_limb_count == 0) ||
                (ct.sprout_bits > 0 && ct.sprout_limb_count == ctx.shadow_count()),
            "gl_device_conj_transpose: invalid sprout state");
    if (ct.sprout_bits != 0) {
        gl_device_require_sprout_capacity(
            ctx, ct.active_sprout_segment_bits(),
            "grafted conjugate-transpose keyswitch");
    }

    const size_t limbs = ct.limb_count();
    const size_t sc = ct.sprout_limb_count;
    const size_t total = limbs + sc;
    gl_device_require(ct.comps[0]->limb_count() == ct.comps[1]->limb_count(),
            "gl_device_conj_transpose: component allocations must match");

    const uint32_t* const tau_w_src = ctx.tau_tables();

    GLSlotMap ct_slots[] = {gl_device_component_slots(ctx, ct, 0),
                            gl_device_component_slots(ctx, ct, 1)};
    const auto scratch_slots = gl_device_component_slots(ctx, ct, 0, true);
    const auto axis = [&](GLAxis ax, GLNTTDirection dir) {
        for (size_t c = 0; c < 2; ++c) gl_device_transform_poly(ctx, *ct.comps[c], ct_slots[c], ax, dir);
    };

    const GLDomain input = ct.state_known ? ct.domain : GLDomain::EvalXYW;
    const bool grafted = ct.sprout_bits != 0;
    gl_device_require(input == GLDomain::EvalW || input == GLDomain::EvalXW || input == GLDomain::EvalXYW,
        "conjugate transpose requires evaluated W");
    if (input == GLDomain::EvalXYW && grafted) axis(GLAxis::Y, GLNTTDirection::kInverse);
    if (input != GLDomain::EvalW && grafted) axis(GLAxis::X, GLNTTDirection::kInverse);

    const auto finish = [&] {
        if (grafted) axis(GLAxis::X, GLNTTDirection::kInverse);
        if (ct.state_known) ct.set_state(GLDomain::EvalW, ct.message_state);
    };
    if (!grafted) {
        const auto b_component = gl_device_keyswitch_component(ct, 0);
        const auto a_component = gl_device_keyswitch_component(ct, 1);
        big_keyswitch(ctx.keyswitch_at(ct.level, ctx.n(), 0, true),
                      {{gl_device_read_only(a_component.units), {}, &ctx.conj_transpose_key(ct.level)}},
                      b_component, a_component, {.output = GLDomain::EvalW, .input = input, .transpose = true});
        return finish();
    }
    const size_t bridge_bytes = gl_device_prepare_conjugate_transpose(ctx, ct.level, ct.sprout_bits);
    GLScratch operation_memory(ctx.scratch(), bridge_bytes);
    GLMutablePlanePairs tau;
    const size_t words = ctx.n() * ctx.n() * ctx.phi();
    int32_t* const staging = operation_memory.data() + bridge_bytes / sizeof(int32_t) - 2 * total * words;
    for (size_t z = 0; z < total; ++z) tau.push_back(staging + 2 * z * words, staging + (2 * z + 1) * words);
    // The a leg finishes before the b leg overwrites its source component.
    for (int leg = 1; leg >= 0; --leg) {
        std::vector<GLTauArgs> planes(total);
        for (size_t z = 0; z < total; ++z) {
            const size_t in_slot = ct_slots[leg][z].first;
            const size_t out_slot = ct_slots[1][z].first;
            const uint32_t table_limb = ct_slots[leg][z].second;
            const auto roots = ctx.tables().i_roots(table_limb);
            const GLSModConst& c = ctx.tables().smod(table_limb);
            planes[z] = {ct.comps[leg]->plane(in_slot, 0),
                         ct.comps[leg]->plane(in_slot, 1),
                         leg == 1 ? tau.u[z] : ct.comps[1]->plane(out_slot, 0),
                         leg == 1 ? tau.v[z] : ct.comps[1]->plane(out_slot, 1),
                         roots[0], roots[1], c.q, c.q_inv};
        }
        launch_tau(planes.data(), planes.size(), tau_w_src, ctx.n(), ctx.phi());
    }

    gl_device_transform_poly(ctx, *ct.comps[1], ct_slots[1], GLAxis::X, GLNTTDirection::kForward);
    GLNTTLaunch launch;
    launch.dir = GLNTTDirection::kForward;
    for (size_t z = 0; z < total; ++z)
        for (uint32_t part = 0; part < 2; ++part)
            launch.planes.push_back({part ? tau.v[z] : tau.u[z], scratch_slots[z].second, part});
    gl_device_ntt(launch, ctx.tables(), GLAxis::X, ctx.n());

    const auto source = gl_device_keyswitch_input(tau, limbs, {GLKeyswitchKind::ConjugateTranspose});
    gl_device_grafted_galois(ctx, ct.level, ct.sprout_bits, {&source, 1}, gl_device_keyswitch_component(ct, 1),
                             gl_device_keyswitch_component(ct, 0), false);
    ct.mark_sprout_folded();

    std::swap(ct.comps[0], ct.comps[1]);
    std::swap(ct_slots[0], ct_slots[1]);

    finish();
}

}  // namespace cuda_gl
