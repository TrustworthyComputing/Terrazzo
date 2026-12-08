#include <cstddef>
#include <vector>

#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/keyswitch/gl_device_keyswitch.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "operations/core/gl_device_operation_internal.hpp"

namespace cuda_gl {
void gl_device_relin_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLRescaleStep* step) {
    gl_device_require_state(ct, GLDomain::EvalXW, ct.message_state, "relinearization input");
    gl_device_require(ct.comp_count() == 3 && ct.comps[2], "relinearization requires three components");
    if (ct.sprout_bits) gl_device_prepare_sprout(ctx, ct, [](double bits) { return bits; }, "relinearization");
    auto term = gl_device_keyswitch_input(ct, *ct.comps[2]);
    term.source_segment_bits = ct.sprout_bits ? ct.active_sprout_segment_bits() : -1.0;
    gl_device_run_keyswitch(ctx, ct, {&term, 1}, step);
}

}  // namespace cuda_gl
