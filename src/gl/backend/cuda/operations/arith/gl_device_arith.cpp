#include "runtime/gl_device_require.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <cuda_runtime_api.h>

#include "runtime/cuda_check.cuh"
#include "math/elementwise/gl_elementwise.hpp"
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_operation_internal.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "operations/core/gl_device_ciphertext_shape.hpp"
#include "runtime/gl_device_plane_ops.hpp"
#include "operations/arith/gl_device_scalar_internal.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {

GLDeviceCiphertext gl_device_allocate_active_like_at(GLDeviceContext& ctx,
                                        const GLDeviceCiphertext& src,
                                        size_t level) {
    gl_device_require(src.side_limb_count == 0,
        "cuda_gl arithmetic allocation: ModRaise side limbs must be consumed first");
    gl_device_require(!(level > src.level),
        "cuda_gl arithmetic allocation: cannot raise the source level");
    gl_device_require((src.sprout_bits == 0) == (src.sprout_limb_count == 0),
        "cuda_gl arithmetic allocation: inconsistent sprout metadata");
    GLCiphertextMetadata metadata = src;
    metadata.level = level;
    return gl_device_allocate_ciphertext(ctx, metadata, src.comp_count(), src.comps.front()->y_extent());
}

GLDeviceCiphertext gl_device_allocate_active_like(GLDeviceContext& ctx,
                                     const GLDeviceCiphertext& src) {
    return gl_device_allocate_active_like_at(ctx, src, src.level);
}

void gl_device_copy_into(GLDeviceCiphertext& dst, const GLDeviceCiphertext& src) {
    std::vector<GLPlaneCopy> copies;
    for_each_ciphertext_plane_pair(src, dst, src.limb_count(), src.sprout_limb_count, [&](size_t, GLCiphertextPlaneKind, size_t, size_t,
                            const int32_t* source, int32_t* destination) {
            copies.push_back({destination, source});
        });
    gl_device_copy_planes(copies, src.comps[0]->plane_elems());
    const auto layout = std::tuple{dst.shadow_base_slot, dst.shadow_slots, dst.side_base_slot};
    static_cast<GLCiphertextMetadata&>(dst) = src;
    std::tie(dst.shadow_base_slot, dst.shadow_slots, dst.side_base_slot) = layout;
}

GLDeviceCiphertext gl_device_clone(GLDeviceContext& ctx, const GLDeviceCiphertext& src) {
    GLDeviceCiphertext out = gl_device_allocate_active_like(ctx, src);
    gl_device_copy_into(out, src);
    return out;
}

namespace {

void check_binary(const GLDeviceContext& ctx,
                  const GLDeviceCiphertext& lhs,
                  const GLDeviceCiphertext& rhs,
                  const char* who) {
    gl_device_require(lhs.level == rhs.level, std::string(who).append(": level mismatch").c_str());
    gl_device_require(lhs.sprout_limb_count == rhs.sprout_limb_count,
            std::string(who).append(": sprout limb count mismatch").c_str());
    gl_device_require(lhs.sprout_limb_count == 0 || lhs.sprout_bits == rhs.sprout_bits,
            std::string(who).append(": sprout_bits mismatch").c_str());
    gl_device_require(lhs.level <= ctx.max_level(),
            std::string(who).append(": level above max_level()").c_str());
    gl_device_require(lhs.comp_count() >= 2 && rhs.comp_count() >= 2,
            std::string(who).append(": need at least 2 components").c_str());
    gl_device_require(lhs.comps[0] != nullptr && rhs.comps[0] != nullptr &&
                lhs.comps[0]->plane_elems() == rhs.comps[0]->plane_elems() &&
                lhs.comps[0]->y_extent() == rhs.comps[0]->y_extent(),
            std::string(who).append(": physical Y extent mismatch").c_str());
    for (const auto* ct : {&lhs, &rhs})
        for (const auto& comp : ct->comps) gl_device_require(comp != nullptr, "null component");
}

std::unique_ptr<GLDevicePoly3D> poly_like(const GLDevicePoly3D& ref, size_t limb_count) {
    return std::make_unique<GLDevicePoly3D>(ref.n(), ref.phi(), limb_count, ref.y_extent());
}

}  // namespace

void gl_device_add_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& dst, const GLDeviceCiphertext& rhs, bool subtract) {
    const char* who = subtract ? "gl_device_sub_inplace" : "gl_device_add_inplace";
    check_binary(ctx, dst, rhs, who);
    gl_device_require(dst.scale == rhs.scale,
            (std::string(who) + ": scale mismatch").c_str());
    gl_device_require(dst.comp_count() == rhs.comp_count(),
            (std::string(who) + ": component count mismatch").c_str());

    double result_segment_bits = 0.0;
    if (dst.sprout_limb_count != 0) {
        result_segment_bits = gl_device_prepare_sprout(ctx, dst, [&](double bits) {
            return gl_device_sprout_sum_segment_bits(bits, &dst == &rhs ? bits : rhs.active_sprout_segment_bits());
        }, who);
    }

    const size_t limbs = dst.limb_count();
    const size_t count = dst.comps[0]->plane_elems();
    std::vector<GLLinearPlane> planes;
    planes.reserve(dst.comp_count() *
                   (limbs + dst.sprout_limb_count) *
                   GLDevicePoly3D::kPartCount);
    for_each_ciphertext_plane_pair(
        dst, rhs, limbs, dst.sprout_limb_count,
        [&](size_t, GLCiphertextPlaneKind kind, size_t index, size_t,
            auto dst_plane, auto rhs_plane) {
            const GLSModConst& c = ctx.tables().smod(gl_device_table_limb(ctx, kind, index));
            planes.push_back(gl_linear_plane(dst_plane, rhs_plane, subtract ? -c.one_mont : c.one_mont, c, true));
        });
    launch_add(planes, count, subtract);
    if (dst.sprout_limb_count != 0) dst.sprout_segment_bits = result_segment_bits;
}

void gl_device_add_plain_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLDevicePlaintext& pt) {
    const size_t limbs = ct.limb_count(), shadows = ct.sprout_limb_count;
    gl_device_require(ct.comp_count() >= 2 && pt.poly && pt.poly->limb_count() >= limbs &&
        pt.poly->plane_elems() * (pt.broadcast == 1 ? ctx.n() : pt.broadcast ? ctx.phi() : 1) == ct.comps[0]->plane_elems() && (!shadows || (pt.shadow && pt.shadow->limb_count() >= shadows)),
        "gl_device_add_plain_inplace: plaintext shape mismatch");
    const double bits = shadows ? gl_device_prepare_sprout(ctx, ct, [&](double bits) {
        return gl_device_sprout_sum_segment_bits(bits, ct.sprout_bits);
    }, "gl_device_add_plain_inplace") : 0;
    std::vector<GLLinearPlane> planes;
    for (size_t i = 0; i < limbs + shadows; ++i)
        for (size_t part = 0; part < 2; ++part) {
            const GLSModConst& c = ctx.tables().smod(i < limbs ? i : ctx.shadow_table_base() + i - limbs);
            planes.push_back(i < limbs
                ? gl_linear_plane(ct.comps[0]->plane(i, part), pt.poly->plane(i, part), c.one_mont, c, true)
                : gl_linear_plane(ct.comps[0]->plane(ct.shadow_slot(0, i - limbs), part),
                                  pt.shadow->plane(i - limbs, part), c.one_mont, c, true));
        }
    launch_add(planes, ct.comps[0]->plane_elems(), false, gl_broadcast(pt.broadcast, ctx.n(), ctx.phi()));
    if (shadows) ct.sprout_segment_bits = bits;
}

void gl_device_mult_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& lhs, const GLDeviceCiphertext& rhs) {
    const char* who = "gl_device_mult_inplace";
    const bool square = &lhs == &rhs;
    check_binary(ctx, lhs, rhs, who);
    gl_device_require(lhs.comp_count() == 2 && rhs.comp_count() == 2,
            (std::string(who) + ": expected 2-component inputs").c_str());

    const long double lhs_scale = lhs.scale;
    const long double rhs_scale = rhs.scale;
    const GLExactScale lhs_exact = lhs.exact_scale;
    const GLExactScale rhs_exact = rhs.exact_scale;
    double product_segment_bits = 0.0;
    if (lhs.sprout_limb_count != 0) {
        product_segment_bits = gl_device_prepare_sprout(ctx, lhs, [&](double bits) {
            return gl_device_sprout_product_segment_bits(ctx, bits, square ? bits : rhs.active_sprout_segment_bits(),
                                                         lhs.domain == GLDomain::EvalXW);
        }, who);
    }

    const size_t limbs = lhs.limb_count();
    const size_t count = lhs.comps[0]->plane_elems();
    auto d2 = poly_like(*lhs.comps[0], limbs + lhs.sprout_limb_count);
    std::vector<GLDegree2Plane> planes;
    planes.reserve((limbs + lhs.sprout_limb_count) *
                   GLDevicePoly3D::kPartCount);
    for (size_t i = 0; i < limbs + lhs.sprout_limb_count; ++i) {
        const bool shadow = i >= limbs;
        const size_t index = shadow ? i - limbs : i;
        const auto kind = shadow ? GLCiphertextPlaneKind::Shadow : GLCiphertextPlaneKind::Active;
        const auto& sc = ctx.tables().smod(shadow ? ctx.shadow_table_base() + index : index);
        for (size_t part = 0; part < GLDevicePoly3D::kPartCount; ++part)
            planes.push_back({ciphertext_plane(lhs, 0, kind, index, part),
                ciphertext_plane(lhs, 1, kind, index, part), d2->plane(i, part),
                ciphertext_plane(rhs, 0, kind, index, part),
                ciphertext_plane(rhs, 1, kind, index, part), sc.q, sc.q_inv});
    }
    launch_degree2_product(planes, count, square);
    lhs.scale = square ? lhs_scale * lhs_scale : lhs_scale * rhs_scale;
    lhs.exact_scale = lhs_exact.multiply(rhs_exact);
    if (lhs.sprout_limb_count > 0) lhs.sprout_segment_bits = product_segment_bits;

    if (lhs.sprout_limb_count == 0) gl_device_release_detached_sprout_storage(lhs);
    lhs.comps.emplace_back(std::move(d2));
}

}  // namespace cuda_gl
