#ifndef CUDA_GL_OPERAND_VIEWS_HPP
#define CUDA_GL_OPERAND_VIEWS_HPP

#include "runtime/gl_device_require.hpp"
#include <cstddef>
#include <cstdint>
#include <utility>

#include "operations/core/gl_device_api.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "runtime/gl_device_ciphertext.hpp"

namespace cuda_gl {

enum class GLCiphertextPlaneKind : uint8_t {
    Active,
    Shadow,
};

template <typename Ciphertext>
auto ciphertext_plane(Ciphertext& ct,
                      size_t component,
                      GLCiphertextPlaneKind kind,
                      size_t index,
                      size_t part) {
    const size_t limb = kind == GLCiphertextPlaneKind::Active
        ? index
        : ct.shadow_slot(component, index);
    return ct.comps[component]->plane(limb, part);
}

inline uint32_t gl_device_table_limb(const GLDeviceContext& ctx, GLCiphertextPlaneKind kind, size_t index) {
    return static_cast<uint32_t>(kind == GLCiphertextPlaneKind::Active ? index : ctx.shadow_table_base() + index);
}

// Each component's active limbs, then its shadows.
template <typename Ciphertext, typename Fn>
void for_each_ciphertext_plane(Ciphertext& ct, size_t active_limbs, size_t shadow_limbs, Fn&& fn) {
    const std::pair<GLCiphertextPlaneKind, size_t> ranges[] = {{GLCiphertextPlaneKind::Active, active_limbs},
        {GLCiphertextPlaneKind::Shadow, shadow_limbs}};
    for (size_t component = 0; component < ct.comp_count(); ++component)
        for (const auto& [kind, count] : ranges)
            for (size_t index = 0; index < count; ++index)
                for (size_t part = 0; part < GLDevicePoly3D::kPartCount; ++part)
                    fn(component, kind, index, part, ciphertext_plane(ct, component, kind, index, part));
}

inline std::vector<int32_t*> ciphertext_planes(const GLDeviceCiphertext& ct, size_t active_limbs, size_t shadow_limbs) {
    std::vector<int32_t*> planes;
    for_each_ciphertext_plane(ct, active_limbs, shadow_limbs,
        [&](size_t, GLCiphertextPlaneKind, size_t, size_t, int32_t* plane) { planes.push_back(plane); });
    return planes;
}

template <typename LeftCiphertext, typename RightCiphertext, typename Fn>
void for_each_ciphertext_plane_pair(LeftCiphertext& left,
                                    RightCiphertext& right,
                                    size_t active_limbs,
                                    size_t shadow_limbs,
                                    Fn&& fn) {
    for_each_ciphertext_plane(
        left, active_limbs, shadow_limbs,
        [&](size_t component, GLCiphertextPlaneKind kind, size_t index,
            size_t part, auto left_plane) {
            fn(component, kind, index, part, left_plane,
               ciphertext_plane(right, component, kind, index, part));
        });
}

inline GLMutablePlanePairs gl_device_mutable_plane_pairs(
    GLDevicePoly3D& poly, size_t limb_count, size_t first_limb = 0) {
    gl_device_require(!(first_limb > poly.limb_count()) && !(limb_count > poly.limb_count() - first_limb),
        "gl_device_mutable_plane_pairs: limb range out of bounds");
    GLMutablePlanePairs result(limb_count);
    for (size_t limb = first_limb; limb < first_limb + limb_count; ++limb) {
        result.push_back(poly.plane(limb, 0), poly.plane(limb, 1));
    }
    return result;
}

inline GLKeyswitchComponent gl_device_keyswitch_component(
    GLDeviceCiphertext& ct, size_t component) {
    GLKeyswitchComponent result;
    result.units = gl_device_mutable_plane_pairs(*ct.comps.at(component), ct.limb_count());
    for (size_t j = 0; j < ct.sprout_limb_count; ++j) {
        const size_t slot = ct.shadow_slot(component, j);
        result.shadows.push_back(ct.comps[component]->plane(slot, 0),
                                 ct.comps[component]->plane(slot, 1));
    }
    return result;
}

inline std::vector<GLKeyswitchComponent> gl_device_keyswitch_components(GLDeviceCiphertext& ct) {
    std::vector<GLKeyswitchComponent> result;
    for (size_t c = 0; c < ct.comp_count(); ++c) result.push_back(gl_device_keyswitch_component(ct, c));
    return result;
}

}  // namespace cuda_gl

#endif  // CUDA_GL_OPERAND_VIEWS_HPP
