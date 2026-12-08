#ifndef CUDA_GL_ELEMENTWISE_GL_ELEMENTWISE_HPP
#define CUDA_GL_ELEMENTWISE_GL_ELEMENTWISE_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime_api.h>

#include "runtime/gl_device_fastdiv.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {

inline constexpr size_t kMaxElementwisePlanes = 256;
inline constexpr int kElementwiseThreads = 256;
inline constexpr int kElementwiseMaxBlocks = 512;

inline constexpr size_t kMaxAffineTerms = 3;

struct GLAffineCoefficients {
    int32_t scalar[kMaxAffineTerms]{}, constant = 0, q = 0;
    uint32_t q_inv = 0;
    uint8_t terms = 0;
};
struct GLDegree2Plane {
    int32_t* d0 = nullptr;
    int32_t* d1 = nullptr;
    int32_t* d2 = nullptr;
    const int32_t* r0 = nullptr;
    const int32_t* r1 = nullptr;
    int32_t q = 0;
    uint32_t q_inv = 0;
};

struct GLTensorPlane : GLDegree2Plane {
    const int32_t* src[3][kMaxAffineTerms]{};
    GLAffineCoefficients coeff;
    int32_t product = 0;
    bool scale_product = false;
};

struct GLPointwiseMulPlane {
    int32_t* o0 = nullptr;
    int32_t* o1 = nullptr;
    const int32_t* c0 = nullptr;
    const int32_t* c1 = nullptr;
    const int32_t* m = nullptr;
    GLSModConst smod{};
};

inline constexpr int kMaxPointwiseMulPlanes = 64;
inline constexpr int kPointwiseMulMaxBlocks = 2048;

// dst = (add ? dst : 0) + sum of scalar * src + constant; a unit add or subtract reads src[0] only.
struct GLLinearPlane {
    const int32_t* src[kMaxAffineTerms]{};
    int32_t* dst = nullptr;
    GLAffineCoefficients coeff;
    bool add = false;
};

inline GLLinearPlane gl_linear_plane(int32_t* dst, const int32_t* src, int32_t scalar, const GLSModConst& c,
                                     bool add) {
    return {{src}, dst, {{scalar}, 0, c.q, c.q_inv, 1}, add};
}

// A broadcast source plane (mode 1: [Y][W], 2: [Y][X], 3: one Y slice).
struct GLBroadcast {
    int mode = 0;
    uint32_t n_shift = 0;
    GLFastDiv slice;
};
inline GLBroadcast gl_broadcast(int mode, size_t n, size_t phi) {
    return mode ? GLBroadcast{mode, uint32_t(__builtin_ctzll(n)), GLFastDiv(uint32_t(n * phi))} : GLBroadcast{};
}

void launch_degree2_product(const std::vector<GLDegree2Plane>& planes, size_t count, bool square);
// Streaming reads bypass the cache for sources read once.
void launch_linear(const std::vector<GLLinearPlane>& planes, size_t count, bool streaming = true,
                   cudaStream_t stream = nullptr);
void launch_add(const std::vector<GLLinearPlane>& planes, size_t count, bool subtract = false, GLBroadcast broadcast = {});
void launch_tensor_affine(const std::vector<GLTensorPlane>& planes, size_t count);
void launch_pointwise_mul(const std::vector<GLPointwiseMulPlane>& planes, size_t count, GLBroadcast broadcast = {});

}  // namespace cuda_gl

#endif  // CUDA_GL_ELEMENTWISE_GL_ELEMENTWISE_HPP
