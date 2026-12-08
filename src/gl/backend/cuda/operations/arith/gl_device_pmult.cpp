#include <cstddef>
#include <cstdint>
#include <vector>

#include "math/elementwise/gl_elementwise.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "operations/arith/gl_device_product_internal.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {
namespace {

void check_pmult(const GLDeviceContext& ctx, const GLDeviceCiphertext& ct,
                 const GLDevicePlaintext& pt) {
    gl_device_require(ct.level == pt.level,
        "PTMul plaintext level mismatch");
    const auto valid = [&](const GLDevicePoly3D* poly, size_t limbs) {
        return poly && poly->n() == ctx.n() && poly->phi() == (pt.broadcast == 2 ? 1 : ctx.phi()) &&
            poly->y_extent() == (pt.broadcast == 1 ? 1 : ct.comps[0]->y_extent()) && poly->limb_count() >= limbs;
    };
    gl_device_require(valid(pt.poly.get(), ct.limb_count()),
        "PTMul invalid plaintext geometry");
    gl_device_require(!ct.sprout_bits || valid(pt.shadow.get(), ct.sprout_limb_count),
        "PTMul invalid plaintext sprouts");
}

std::vector<GLPointwiseMulPlane> pmult_slots(GLDeviceContext& ctx,
                                             GLDeviceCiphertext& ct,
                                             const GLDevicePlaintext& pt,
                                             bool grafted) {
    std::vector<GLPointwiseMulPlane> slots;
    const size_t limbs = ct.limb_count();
    slots.reserve((limbs + ct.sprout_limb_count) * GLDevicePoly3D::kPartCount);
    for (size_t i = 0; i < limbs + (grafted ? ct.sprout_limb_count : 0); ++i) {
        const bool shadow = i >= limbs;
        const size_t index = shadow ? i - limbs : i;
        const size_t limb = shadow ? ctx.shadow_table_base() + index : index;
        const auto kind = shadow ? GLCiphertextPlaneKind::Shadow : GLCiphertextPlaneKind::Active;
        for (size_t part = 0; part < GLDevicePoly3D::kPartCount; ++part) {
            GLPointwiseMulPlane slot;
            slot.o0 = ciphertext_plane(ct, 0, kind, index, part);
            slot.o1 = ciphertext_plane(ct, 1, kind, index, part);
            slot.c0 = slot.o0;
            slot.c1 = slot.o1;
            slot.m = (shadow ? pt.shadow : pt.poly)->plane(index, part);
            slot.smod = ctx.tables().smod(limb);
            slots.push_back(slot);
        }
    }
    return slots;
}

}  // namespace

void gl_device_pmult_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
    const GLDevicePlaintext& pt) {
    gl_device_require(gl_device_storage_ok(ctx, ct) && std::isfinite(ct.scale) && ct.scale > 0,
                      "PTMul: invalid ciphertext");
    check_pmult(ctx, ct, pt);
    gl_device_require(!ct.state_known || ct.domain == pt.domain,
        "PTMul requires the ciphertext in the plaintext's domain");
    const auto metadata = gl_device_product_metadata(ctx, ct, pt.scale, -1, &ct, pt.sprout_bits, pt.domain == GLDomain::EvalXW);
    const bool grafted = ct.sprout_bits != 0;
    const auto slots = pmult_slots(ctx, ct, pt, grafted);
    const size_t count = ct.comps[0]->plane_elems();
    launch_pointwise_mul(slots, count, gl_broadcast(pt.broadcast, ctx.n(), ctx.phi()));
    static_cast<GLCiphertextMetadata&>(ct) = metadata;
}

}  // namespace cuda_gl
