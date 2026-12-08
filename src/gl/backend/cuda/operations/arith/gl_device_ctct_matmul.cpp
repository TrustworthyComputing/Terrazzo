#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>
#include "runtime/gl_device_array.hpp"
#include "operations/core/gl_device_sprout.hpp"

#include "runtime/cuda_check.cuh"
#include "operations/arith/gl_device_transform_internal.hpp"
#include "runtime/gl_device_batch.cuh"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "operations/core/gl_device_api.hpp"
#include "operations/arith/gl_device_product_internal.hpp"
#include "operations/arith/gl_device_product.hpp"
#include "runtime/gl_device_ciphertext.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "operations/keyswitch/gl_device_keyswitch.hpp"
#include "operations/arith/gl_device_matmul_kernels.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {
namespace {

std::unique_ptr<GLDevicePoly3D> make_component(GLDeviceContext& ctx, const GLDeviceCiphertext& like) {
    return std::make_unique<GLDevicePoly3D>(ctx.n(), ctx.phi(), like.limb_count() + like.shadow_slots, ctx.n());
}

}  // namespace

void gl_device_ctct_matmul(GLDeviceContext& ctx, GLDeviceCiphertext& out, GLDeviceCiphertext& ct1,
                           GLDeviceCiphertext& ct2, bool consume) {
    gl_device_check_product_input(ctx, ct1);
    gl_device_check_product_input(ctx, ct2);
    gl_device_require(!ct1.state_known || ct1.domain == GLDomain::EvalXYW || ct1.domain == GLDomain::EvalXW,
        "CCMM lhs requires evaluated X/W");
    gl_device_require(!ct2.state_known || ct2.domain == GLDomain::EvalXYW || ct2.domain == GLDomain::EvalXW ||
        ct2.domain == GLDomain::EvalW, "CCMM rhs requires evaluated W");
    gl_device_require(ct1.level == ct2.level && ct1.sprout_bits == ct2.sprout_bits,
        "CCMM input boundary mismatch");
    gl_device_require(&out != &ct1 && &out != &ct2,
        "CCMM output must not alias an input");
    const bool grafted = ct1.sprout_bits != 0;
    const double segment_bits = grafted ? gl_device_sprout_product_segment_bits(
        ctx, ct1.active_sprout_segment_bits(), ct2.active_sprout_segment_bits()) : 0;
    auto metadata = gl_device_product_metadata(ctx, ct1, ct2.scale, segment_bits);
    metadata.exact_scale = ct1.exact_scale.multiply(ct2.exact_scale);
    gl_device_require_sprout_capacity(ctx, metadata.sprout_segment_bits, "CCMM product");
    GLCiphertextMetadata output_metadata = metadata;
    output_metadata.shadow_base_slot =
        ct1.shadow_slots ? ct1.limb_count() : 0;
    const size_t phi = ctx.phi();
    gl_device_require(!consume || &ct1 != &ct2, "CCMM: consumed inputs must be distinct");
    GLDeviceCiphertext* const consume1 = consume ? &ct1 : nullptr;
    GLDeviceCiphertext* const consume2 = consume ? &ct2 : nullptr;
    const GLLimbTables* d_limbs = ctx.tables().device_limb_tables();
    const uint32_t* const tau_w_src = ctx.tau_tables();

    gl_device_prepare_ctct_matmul(ctx, ct1.level, ct1.sprout_bits);

    if (consume) {
        gl_device_compact_to_active_storage(*consume1);
        gl_device_compact_to_active_storage(*consume2);
    }
    const bool rhs_eval_x = !ct2.state_known || ct2.domain != GLDomain::EvalW;
    std::unique_ptr<GLDevicePoly3D> own[2][2];
    std::array<std::vector<const int32_t*>, 2> lhs, rhs;
    const auto scratch = gl_device_component_slots(ctx, ct1, 0, true);
    const auto prepare = [&](const GLDeviceCiphertext& src, GLDeviceCiphertext* owned,
                             std::unique_ptr<GLDevicePoly3D> (&dest)[2],
                             std::array<std::vector<const int32_t*>, 2>& planes, bool inverse_x) {
        const bool inverse_y = !src.state_known || src.domain == GLDomain::EvalXYW;
        for (size_t c = 0; c < 2; ++c) {
            const auto slots = gl_device_component_slots(ctx, src, c);
            if (owned || inverse_y || inverse_x) {
                dest[c] = owned ? std::move(owned->comps[c]) : make_component(ctx, src);
                const GLDevicePoly3D* from = owned ? nullptr : src.comps[c].get();
                if (inverse_y) {
                    gl_device_transform_poly(ctx, *dest[c], scratch, GLAxis::Y,
                        GLNTTDirection::kInverse, from, &slots);
                    from = nullptr;
                }
                if (inverse_x)
                    gl_device_transform_poly(ctx, *dest[c], scratch, GLAxis::X,
                        GLNTTDirection::kInverse, from, from ? &slots : nullptr);
            }
            for (size_t z = 0; z < scratch.size(); ++z)
                for (size_t part = 0; part < 2; ++part)
                    planes[c].push_back(dest[c] ? dest[c]->plane(scratch[z].first, part)
                                                : src.comps[c]->plane(slots[z].first, part));
        }
    };
    prepare(ct1, consume1, own[0], lhs, false);
    prepare(ct2, consume2, own[1], rhs, rhs_eval_x);
    if (consume) {
        consume1->comps.clear();
        consume2->comps.clear();
    }

    auto d2 = make_component(ctx, ct1);
    auto d3 = make_component(ctx, ct1);

    // out_c(w, x, col) = sum_k lhs_c(w, x, k) rhs(k, w_src(w), -col), the rhs part opposite and twisted.
    const auto launch_rhs_component = [&](int rc) {
        std::vector<GLMatmulPlane> planes;
        for (size_t i = 0; i < scratch.size(); ++i)
            for (uint32_t part = 0; part < GLDevicePoly3D::kPartCount; ++part)
                for (size_t c = 0; c < 2; ++c)
                    planes.push_back({.out = (rc ? c ? d3 : d2 : out.comps[c])->plane(scratch[i].first, part),
                                      .in = lhs[c][2 * i + part], .b = rhs[rc][2 * i + 1 - part],
                                      .limb = scratch[i].second, .part = part, .per_w = 1});
        gl_device_for_each_batch<GLMatmulPlane, kMaxMatmulPlanes>(planes, [&](const auto& batch, int count) {
            launch_matmul(batch, count, d_limbs, int(phi * ctx.n()), int(ctx.n()), tau_w_src);
        });
    };

    launch_rhs_component(/*rc=*/1);
    own[1][1].reset();
    out = gl_device_allocate_ciphertext(ctx, output_metadata, 2, ctx.n());
    launch_rhs_component(/*rc=*/0);
    own[1][0].reset();
    own[0][0].reset();
    own[0][1].reset();

    if (out.state_known) out.set_state(GLDomain::EvalXW, out.message_state);
    out.sprout_segment_bits = output_metadata.sprout_segment_bits;
    // d2 and d3 take the conjugate-transpose and matmul keys in one shared keyswitch.
    const GLKeyswitchInput terms[] = {
        gl_device_keyswitch_input(out, *d2, {GLKeyswitchKind::ConjugateTranspose}),
        gl_device_keyswitch_input(out, *d3, {GLKeyswitchKind::Matmul})};
    gl_device_run_keyswitch(ctx, out, terms);
}

}  // namespace cuda_gl
