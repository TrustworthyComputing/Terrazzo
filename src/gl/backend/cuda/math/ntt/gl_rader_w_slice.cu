#include "runtime/gl_device_require.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>
#include "runtime/gl_device_array.hpp"

#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "math/ntt/gl_w127_tensor.hpp"
#include "math/ntt/gl_ntt_cmem.cuh"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"
#include "math/ntt/gl_moddown_output.cuh"

namespace cuda_gl {
namespace {
#include "math/ntt/gl_rader_w_common.cuh"
#include "math/ntt/gl_rader_w_launch.cuh"

// Plane pairs and their finishes fill the 32 KB kernel parameter space.
constexpr size_t kWPairFinishCapacity =
    32500 / (2 * (sizeof(GLPlaneRef) + sizeof(GLModDownEpilogue))) * 2;

}  // namespace

void gl_device_ntt_w(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent) {
    if (launch.planes.empty()) return;
    if (tables.p() == 127) return gl_device_ntt_w127(launch, tables, y_extent);
    const bool oop = launch.planes.front().input != nullptr;
    for (const auto& plane : launch.planes)
        gl_device_require((plane.input != nullptr) == oop && (!oop || launch.dir == GLNTTDirection::kInverse),
                          "W: out of place is an inverse of every plane");
    if (launch.dir == GLNTTDirection::kForward)
        launch_w_forward<0, 16, kMaxSlicePlanesPerLaunch, 17>(launch.planes, launch.stream, tables, y_extent);
    else if (oop)
        launch_w_inverse<kSliceThroughputLanes, kMaxPlanesPerLaunch, kSliceThroughputLanes + 1>(launch, tables, y_extent);
    else
        launch_w_inverse<16, kMaxSlicePlanesPerLaunch, 17>(launch, tables, y_extent);
}

void gl_device_ntt_w(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                     std::span<const GLModDownEpilogue> finish, bool no_acc) {
    gl_device_require(launch.dir == GLNTTDirection::kForward && launch.planes.size() == finish.size(),
                      "W ModDown: one forward finish per plane");
    for (const auto& epilogue : finish)
        gl_device_require((no_acc || epilogue.out == nullptr || epilogue.acc != nullptr) &&
                          (!no_acc || epilogue.output == nullptr), "W ModDown: the finish needs its accumulator");
    if (launch.planes.empty()) return;
    if (tables.p() == 127) return gl_device_ntt_w127(launch, tables, y_extent, finish, no_acc);
    if (no_acc)
        launch_w_forward<2, kLanes, kMaxPlanesPerLaunch, kLanes + 1>(launch.planes, launch.stream, tables, y_extent,
                                                                     finish.data());
    else
        launch_w_forward<5, kLanes, kMaxPlanesPerLaunch, kLanes + 1>(launch.planes, launch.stream, tables, y_extent,
                                                                     finish.data());
}

void gl_device_ntt_w(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                     std::span<const GLAffineRescalePlane> affine) {
    gl_device_require(launch.planes.size() == affine.size(), "W affine: one descriptor per plane");
    const bool forward = launch.dir == GLNTTDirection::kForward;
    std::vector<GLAffineRescalePlane> planes(affine.begin(), affine.end());
    for (size_t i = 0; i < planes.size(); ++i) {
        gl_device_require(planes[i].terms <= kGlAffineRescaleMaxTerms, "W affine: too many terms");
        for (unsigned t = 0; t < planes[i].terms; ++t) {
            gl_device_require(planes[i].sources[t] != nullptr, "W affine: missing source");
            // The forward finish takes its scalars with n_mont folded in.
            if (forward) planes[i].scalars[t] = smul(planes[i].scalars[t], planes[i].n_mont,
                                                     tables.smod(launch.planes[i].limb));
        }
    }
    if (tables.p() == 127) return gl_device_ntt_w127(launch, tables, y_extent, planes);
    constexpr size_t capacity = 32500 / (sizeof(GLPlaneRef) + sizeof(GLAffineRescalePlane));
    if (forward)
        launch_w_forward<4, kLanes, capacity, kLanes + 1>(launch.planes, launch.stream, tables, y_extent, planes.data());
    else
        launch_w_inverse<16, capacity, 17, 2>(launch, tables, y_extent, planes.data());
}

void gl_device_ntt_w(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                     std::span<const GLWProductSource> products, uint32_t rhs_y_mask) {
    gl_device_require(launch.dir == GLNTTDirection::kInverse && products.size() == launch.planes.size(),
                      "W product: one source pair per plane of an inverse");
    for (const auto& source : products)
        gl_device_require(source.lhs != nullptr && source.rhs != nullptr, "W product: invalid plane descriptor");
    if (launch.planes.empty()) return;
    if (tables.p() == 127) return gl_device_ntt_w127(launch, tables, y_extent, products, rhs_y_mask);
    launch_w_inverse<kSliceThroughputLanes, kMaxPlanesPerLaunch, kSliceThroughputLanes + 1, 1>(
        launch, tables, y_extent, products.data(), rhs_y_mask);
}

void gl_device_ntt_w_pairs(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                           std::span<const GLModDownEpilogue> finish) {
    gl_device_require(launch.planes.size() % 2 == 0 && finish.size() == launch.planes.size(),
                      "W pairs: (re, im) plane pairs, a finish per plane");
    for (const auto& epilogue : finish)
        gl_device_require(epilogue.acc != nullptr && epilogue.out != nullptr, "W pairs for ModDown: invalid pair");
    if (tables.p() == 127) return gl_device_ntt_w127_pairs(launch, tables, y_extent, finish);
    launch_w_forward<1, 16, kWPairFinishCapacity, 17, true>(launch.planes, launch.stream, tables, y_extent,
                                                            finish.data());
}

}  // namespace cuda_gl
