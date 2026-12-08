#include "runtime/gl_device_require.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include <cuda_runtime_api.h>

#include "runtime/cuda_check.cuh"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "operations/keyswitch/gl_device_keyswitch.hpp"
#include "operations/keyswitch/gl_keyswitch_host_utils.hpp"
#include "runtime/gl_device_plane_ops.hpp"
#include "math/modarith.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {

std::shared_ptr<GLRescaleTables> gl_device_make_rescale_tables(
    const GLNTTTables& tables, std::vector<uint32_t> units,
    std::vector<uint32_t> shadows) {
    if (units.empty() || units.size() + shadows.size() > kGlKsMaxQp ||
        shadows.size() > kGlMaxShadows)
        throw std::invalid_argument("gl_device_rescale: invalid basis size");
    std::vector<uint32_t> all = units;
    all.insert(all.end(), shadows.begin(), shadows.end());
    std::sort(all.begin(), all.end());
    if (all.back() >= tables.limb_count() ||
        std::adjacent_find(all.begin(), all.end()) != all.end())
        throw std::invalid_argument("gl_device_rescale: invalid or duplicate table limb");
    auto data = std::make_shared<GLRescaleTables>();
    data->q_limbs = std::move(units);
    data->shadow_limbs = std::move(shadows);
    initialize_rescale_tables(tables, data->q_limbs, data->shadow_limbs,
        data->drop_tables, data->fused_dst, data->device_tables);
    if (!data->shadow_limbs.empty()) data->shadow_crt = gl_make_shadow_crt_consts(tables, data->shadow_limbs, 0);
    for (uint32_t limb : data->q_limbs) {
        const uint64_t q = tables.modulus(limb);
        uint64_t inverse = 1;
        for (auto& row : data->inverse_pow2) {
            row.push_back(gl_host_to_mont_centered(inverse, tables.host_mont(limb)));
            inverse = (inverse + (inverse & 1 ? q : 0)) / 2;
        }
    }
    return data;
}

size_t gl_device_rescale_scratch_bytes(GLDeviceContext& ctx, size_t level, size_t y_extent, size_t components) {
    validate_rescale_extent(ctx, y_extent);
    gl_device_require(components != 0, "gl_device_rescale: invalid scratch dimensions");
    (void)ctx.rescale_tables_at(level);
    return 2 * components * (level + 1) * ctx.n() * ctx.phi() * y_extent * sizeof(int32_t);
}

void gl_device_fold_shadows(
    GLDeviceContext& ctx, size_t level, size_t sprout_bits, double source_bits,
    std::span<const GLKeyswitchComponent> components, size_t y_extent, uint64_t scalar) {
    validate_rescale_extent(ctx, y_extent);
    auto& data = ctx.rescale_tables_at(level);
    const size_t sc = data.shadow_limbs.size();
    auto fc = data.shadow_crt;
    const auto source_count = gl_certified_shadow_prefix(fc, source_bits);
    gl_device_require(source_bits >= 0.0 && source_count.has_value(), "sprout fold: source bound exceeds shadow capacity");
    fc.shadow_count = static_cast<int>(*source_count);
    fc.mask = (uint64_t{1} << sprout_bits) - 1;
    std::vector<GLPlaneRef> sources, planes;
    std::vector<GLSproutFoldArgs> args(components.size());
    for (size_t c = 0; c < components.size(); ++c) {
        const auto& shadows = components[c].shadows;
        gl_device_require(sprout_bits != 0 && sprout_bits < 32 && shadows.u.size() == sc && shadows.v.size() == sc,
            "gl_device_fold_shadows: malformed shadow fold");
        const auto component_planes = ks_planes(shadows, data.shadow_limbs);
        sources.insert(sources.end(), component_planes.begin(), component_planes.begin() + 2 * *source_count);
        planes.insert(planes.end(), component_planes.begin(), component_planes.end());
        for (size_t j = 0; j < sc; ++j) {
            args[c].sh_u[j] = args[c].relift_u[j] = shadows.u[j];
            args[c].sh_v[j] = args[c].relift_v[j] = shadows.v[j];
        }
        args[c].fc = fc;
        args[c].relift_count = static_cast<int>(sc);
        args[c].scale = static_cast<uint32_t>(scalar);
    }
    launch_inverse_wx(sources, ctx.tables(), nullptr, y_extent);
    launch_sprout_fold(args.data(), args.size(), data.fused_dst + data.q_limbs.size(),
        ctx.tables().device_limb_tables(), ctx.n() * ctx.phi() * y_extent, nullptr);
    launch_forward_xw(planes, ctx.tables(), nullptr, y_extent);
}

}  // namespace cuda_gl
