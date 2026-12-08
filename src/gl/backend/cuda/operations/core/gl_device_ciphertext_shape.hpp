#ifndef CUDA_GL_DEVICE_CIPHERTEXT_SHAPE_HPP
#define CUDA_GL_DEVICE_CIPHERTEXT_SHAPE_HPP

#include "operations/core/gl_device_api.hpp"

namespace cuda_gl {

inline bool valid_tile_extent(size_t n, size_t extent) {
    return extent && extent < n && n % extent == 0 && (extent & (extent - 1)) == 0;
}

inline size_t ciphertext_extent(const GLDeviceCiphertext& ct, size_t components = 2) {
    if (ct.comp_count() != components || ct.comps.empty() || !ct.comps[0]) return 0;
    const size_t extent = ct.comps[0]->y_extent();
    for (const auto& component : ct.comps)
        if (!component || component->y_extent() != extent) return 0;
    return extent;
}

inline GLDeviceCiphertext gl_device_allocate_ciphertext(
    GLDeviceContext& ctx, const GLCiphertextMetadata& metadata,
    size_t components, size_t y_extent) {
    GLDeviceCiphertext out;
    static_cast<GLCiphertextMetadata&>(out) = metadata;
    const size_t units = out.limb_count();
    out.side_base_slot = out.side_limb_count ? units : 0;
    out.shadow_base_slot = out.shadow_slots ? units + out.side_limb_count : 0;
    const size_t slots = units + out.side_limb_count + out.shadow_slots;
    for (size_t c = 0; c < components; ++c)
        out.comps.emplace_back(std::make_unique<GLDevicePoly3D>(
            ctx.n(), ctx.phi(), slots, y_extent));
    return out;
}

GLDeviceCiphertext gl_device_allocate_active_like_at(
    GLDeviceContext& ctx, const GLDeviceCiphertext& src, size_t level);
GLDeviceCiphertext gl_device_allocate_active_like(
    GLDeviceContext& ctx, const GLDeviceCiphertext& src);

}  // namespace cuda_gl
#endif
