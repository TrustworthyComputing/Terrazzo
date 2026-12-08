#pragma once

#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_operand_views.hpp"

namespace cuda_gl {

using GLSlotMap = std::vector<std::pair<size_t, uint32_t>>;

inline GLSlotMap gl_device_component_slots(
    const GLDeviceContext& ctx, const GLDeviceCiphertext& ct, size_t component,
    bool compact = false) {
    GLSlotMap slots;
    for (size_t l = 0; l < ct.limb_count(); ++l)
        slots.emplace_back(l, static_cast<uint32_t>(l));
    for (size_t j = 0; j < ct.sprout_limb_count; ++j)
        slots.emplace_back(compact ? ct.limb_count() + j : ct.shadow_slot(component, j),
                           static_cast<uint32_t>(ctx.shadow_table_base() + j));
    return slots;
}

inline void gl_device_append_ntt_planes(GLNTTLaunch& launch, GLDevicePoly3D& poly,
    const GLSlotMap& slots, const GLDevicePoly3D* source = nullptr,
    const GLSlotMap* source_slots = nullptr) {
    for (size_t i = 0; i < slots.size(); ++i)
        for (uint32_t part = 0; part < GLDevicePoly3D::kPartCount; ++part)
            launch.planes.push_back({poly.plane(slots[i].first, part), slots[i].second, part,
                source ? source->plane(source_slots->at(i).first, part) : nullptr});
}

inline void gl_device_transform_poly(GLDeviceContext& ctx, GLDevicePoly3D& poly,
    const GLSlotMap& slots, GLAxis axis, GLNTTDirection direction,
    const GLDevicePoly3D* source = nullptr, const GLSlotMap* source_slots = nullptr) {
    GLNTTLaunch launch;
    launch.dir = direction;
    gl_device_append_ntt_planes(launch, poly, slots, source, source_slots);
    gl_device_ntt(launch, ctx.tables(), axis, poly.y_extent());
}

inline void gl_device_transform_poly(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
    GLAxis axis, GLNTTDirection direction, size_t component = ~size_t{0}) {
    GLNTTLaunch launch;
    launch.dir = direction;
    for (size_t c = 0; c < ct.comp_count(); ++c)
        if (component == ~size_t{0} || component == c)
            gl_device_append_ntt_planes(launch, *ct.comps[c], gl_device_component_slots(ctx, ct, c));
    gl_device_ntt(launch, ctx.tables(), axis, ct.comps[0]->y_extent());
}

}  // namespace cuda_gl
