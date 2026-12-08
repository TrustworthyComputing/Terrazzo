#include "runtime/gl_device_require.hpp"
#include "operations/keyswitch/gl_keyswitch_host_utils.hpp"

#include <array>
#include <functional>

namespace cuda_gl {

void gl_device_moddown(
    std::span<const GLBConvPtrs> stages, const GLModUpPlan& plan,
    const std::vector<uint32_t>& target_limbs,
    const std::vector<GLModDownEpilogue>& epilogues,
    const GLNTTTables& tables, size_t y_extent, cudaStream_t stream,
    GLModDownTransform transform, std::span<const GLPlaneRef> forward) {
    const size_t targets = target_limbs.size();
    const bool converted = transform == GLModDownTransform::kConvertedXW;
    gl_device_require(targets != 0 && targets == static_cast<size_t>(plan.k_out) &&
        epilogues.size() == 2 * targets * stages.size(),
        "ModDown: invalid prepared basis");
    const size_t elems = tables.n() * tables.phi() * y_extent;
    gl_device_require(y_extent != 0 && y_extent <= tables.n(), "ModDown: unsupported Y extent");
    std::vector<int32_t*> corrections;
    corrections.reserve(2 * targets * stages.size());
    for (const auto& stage : stages) for (size_t j = 0; j < targets; ++j) {
        corrections.push_back(stage.dst_u[j]);
        corrections.push_back(stage.dst_v[j]);
    }
    std::sort(corrections.begin(), corrections.end(), std::less<int32_t*>{});
    const bool shared = std::adjacent_find(corrections.begin(), corrections.end()) != corrections.end();
    const size_t batch = shared ? 1 : stages.size();
    for (size_t base = 0; base < stages.size(); base += batch) {
        const auto components = stages.subspan(base, batch);
        const std::vector<GLModUpPlan> plans(batch, plan);
        if (transform == GLModDownTransform::kNone) {
            launch_ks_bconv_blocked(components, plans, tables.device_limb_tables(), elems, stream, true,
                std::span(epilogues).subspan(2 * base * targets, 2 * batch * targets));
            continue;
        }
        if (!converted)
            launch_ks_bconv_blocked(components, plans, tables.device_limb_tables(), elems, stream,
                                    transform == GLModDownTransform::kWX);
        GLNTTLaunch launch{.stream = stream};
        for (const auto& stage : components) for (size_t j = 0; j < targets; ++j) {
            launch.planes.push_back({stage.dst_u[j], target_limbs[j], 0});
            launch.planes.push_back({stage.dst_v[j], target_limbs[j], 1});
        }
        std::vector<GLModDownEpilogue> finish(
            epilogues.begin() + 2 * base * targets,
            epilogues.begin() + 2 * (base + batch) * targets);
        const auto x_pairs = [&](bool finished, std::span<const GLPlaneRef> plain = {}) {
            std::vector<GLXPair> pairs;
            for (size_t i = 0; i < launch.planes.size(); i += 2)
                pairs.push_back(finished
                    ? GLXPair{launch.planes[i].ptr, launch.planes[i + 1].ptr, finish[i].acc, finish[i + 1].acc,
                              finish[i].out, finish[i + 1].out, nullptr, 0, launch.planes[i].limb,
                              finish[i].m_mont, finish[i].n_mont, finish[i].output, finish[i + 1].output}
                    : GLXPair{.re = launch.planes[i].ptr, .im = launch.planes[i + 1].ptr, .dst = plan.dst,
                              .target = static_cast<uint32_t>(i / 2 % targets)});
            for (size_t i = 0; i < plain.size(); i += 2)
                pairs.push_back({.re = plain[i].ptr, .im = plain[i + 1].ptr, .out_u = plain[i].ptr,
                                 .out_v = plain[i + 1].ptr, .limb = plain[i].limb});
            gl_device_ntt_x_pairs(pairs.data(), pairs.size(), tables.phi() * y_extent, finished,
                                  tables.device_limb_tables(), stream, tables.n());
        };
        const bool replay = std::any_of(finish.begin(), finish.end(), [](const auto& f) { return f.output; });
        if (transform == GLModDownTransform::kW) {
            gl_device_ntt_w_pairs(launch, tables, y_extent, finish);
        } else if (transform == GLModDownTransform::kWX || (converted && !replay)) {
            GLNTTLaunch w = launch;
            if (base == 0) w.planes.insert(w.planes.end(), forward.begin(), forward.end());
            gl_device_ntt(w, tables, GLAxis::W, y_extent);
            x_pairs(true, base == 0 ? forward : std::span<const GLPlaneRef>{});
        } else {
            if (converted) gl_device_ntt(launch, tables, GLAxis::X, y_extent);
            else x_pairs(false);
            gl_device_ntt_w(launch, tables, y_extent, finish);
        }
    }
}

}  // namespace cuda_gl
