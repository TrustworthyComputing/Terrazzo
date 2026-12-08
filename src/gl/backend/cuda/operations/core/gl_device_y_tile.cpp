#include "runtime/gl_device_require.hpp"
#include "operations/core/gl_device_y_tile.hpp"

#include <stdexcept>
#include <vector>
#include "operations/core/gl_device_sprout.hpp"
#include "operations/core/gl_device_ciphertext_shape.hpp"
#include "operations/core/gl_device_operand_views.hpp"

#include <cuda_runtime_api.h>

#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_ciphertext.hpp"
#include "runtime/gl_device_plane_ops.hpp"
#include "operations/core/gl_device_api.hpp"

namespace cuda_gl {

std::vector<GLPlaneCopy> gl_device_tile_egress(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& full,
    const GLDeviceCiphertext& tile) {
    gl_device_require((full.comp_count() == 2 || full.comp_count() == 3) &&
        tile.comp_count() == full.comp_count() &&
        (ciphertext_extent(full, full.comp_count()) == ctx.n() ||
         ciphertext_extent(full, full.comp_count()) == ciphertext_extent(tile, tile.comp_count())) &&
        valid_tile_extent(ctx.n(), ciphertext_extent(tile, tile.comp_count())) &&
        !(full.shadow_slots < tile.sprout_limb_count),
        "cuda_gl Y tile egress shape mismatch");
    std::vector<GLPlaneCopy> planes;
    for_each_ciphertext_plane_pair(tile, full, tile.limb_count(), tile.sprout_limb_count,
        [&](size_t, GLCiphertextPlaneKind, size_t, size_t, const int32_t* from, int32_t* to) {
            planes.push_back({to, from});
        });
    return planes;
}

GLDeviceCiphertext gl_device_y_tile_view(const GLDeviceCiphertext& ct, size_t y, size_t extent) {
    GLDeviceCiphertext view;
    static_cast<GLCiphertextMetadata&>(view) = ct;
    for (const auto& poly : ct.comps) view.comps.push_back(poly->y_tile_view(y, extent));
    return view;
}

GLDeviceCiphertext gl_device_allocate_y_slice_like(GLDeviceContext& ctx,
                                           const GLDeviceCiphertext& src,
                                           size_t y_extent, bool active_only) {
    gl_device_require(valid_tile_extent(ctx.n(), y_extent),
        "cuda_gl Y tile: extent must be a power of two smaller than n and divide n");
    const size_t extent = ciphertext_extent(src, src.comp_count());
    gl_device_require((src.comp_count() == 2 || src.comp_count() == 3) &&
        src.side_limb_count == 0 && (extent == ctx.n() || extent == y_extent || extent == 1),
        "cuda_gl Y tile: unsupported ciphertext geometry");
    gl_device_require(!active_only || (src.sprout_bits == 0 && src.sprout_limb_count == 0),
        "cuda_gl Y tile: active-only allocation has live sprouts");
    GLCiphertextMetadata metadata = src;
    if (active_only) metadata.shadow_slots = metadata.shadow_base_slot = 0;
    return gl_device_allocate_ciphertext(ctx, metadata, src.comp_count(), y_extent);
}

void gl_device_finish_tiles(GLDeviceCiphertext& ct,
                           const GLCiphertextMetadata& output) {
    const size_t allocated_shadows = ct.shadow_slots;
    gl_device_require<std::logic_error>(output.shadow_slots == 0 || output.shadow_slots == allocated_shadows,
        "cuda_gl Y tile output sprout allocation changed width");
    const size_t shadow_base = ct.shadow_base_slot;
    static_cast<GLCiphertextMetadata&>(ct) = output;
    ct.shadow_slots = allocated_shadows;
    ct.shadow_base_slot = shadow_base;
    if (output.shadow_slots == 0) {
        ct.sprout_limb_count = 0;
        ct.sprout_bits = 0;
        gl_device_release_detached_sprout_storage(ct);
    } else {
        gl_device_compact_to_active_storage(ct);
    }
}

}  // namespace cuda_gl
