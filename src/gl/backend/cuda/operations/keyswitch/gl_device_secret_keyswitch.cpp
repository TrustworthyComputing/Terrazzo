#include <cstddef>
#include <vector>

#include <cuda_runtime_api.h>

#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"

#include "runtime/cuda_check.cuh"

namespace cuda_gl {

void gl_device_dense_to_sparse_eval_w_to_coeff_inplace(
    GLDeviceContext& ctx, GLDeviceCiphertext& ct) {
    gl_device_require(ct.comp_count() == 2 && ct.level + 1 == ctx.d2s_q_units() && ct.level <= ctx.max_level() &&
        ct.sprout_bits == 0 && ct.side_limb_count == 0,
        "gl_device_dense_to_sparse_inplace: a sprout-free 2-component ciphertext at q0 (level d2s_q_units() - 1) "
        "without ModRaise side limbs");
    const size_t tile = std::min(ct.comps[0]->y_extent(), GLDeviceContext::kDenseToSparseTile);
    GLKeyswitchData& driver = ctx.dense_to_sparse_keyswitch_at(tile);
    GLScratch memory(ctx.scratch(), driver.scratch_bytes);
    const GLKeyswitchComponent b = gl_device_keyswitch_component(ct, 0), a = gl_device_keyswitch_component(ct, 1);
    const GLKeyswitchTerm term{gl_device_read_only(a.units), gl_device_read_only(a.shadows), &ctx.dense_to_sparse_key()};
    // From EvalW onto coefficients.
    const GLKeyswitchPlan plan{.output = GLDomain::Coeff, .input = GLDomain::EvalW, .b_input = GLDomain::EvalW};
    for (size_t y = 0; y < ct.comps[0]->y_extent(); y += tile) {
        const size_t offset = y * ctx.n() * ctx.phi();
        small_keyswitch(driver, term.offset(offset), b.offset(offset), a.offset(offset), plan);
    }
}

}  // namespace cuda_gl
