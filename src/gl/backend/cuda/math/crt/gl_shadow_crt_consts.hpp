#ifndef CUDA_GL_SHADOW_CRT_CONSTS_HPP
#define CUDA_GL_SHADOW_CRT_CONSTS_HPP

#include <cstddef>
#include <cstdint>
#include "gl/parameters/gl_sprout_capacity.hpp"

namespace cuda_gl {

struct GLShadowCrtConsts {
    int shadow_count = 0;
    int32_t q[kGlMaxShadows] = {};
    uint32_t q_inv[kGlMaxShadows] = {};
    float reciprocal[kGlMaxShadows] = {};
    int32_t inv_two_hat[kGlMaxShadows][kGlMaxShadows] = {};
    int32_t inv_two_i_hat[kGlMaxShadows][kGlMaxShadows] = {};
    uint32_t hat_low[kGlMaxShadows][kGlMaxShadows] = {};
    uint32_t product_low[kGlMaxShadows] = {};
    uint64_t mask = 0;
};

}  // namespace cuda_gl

#endif  // CUDA_GL_SHADOW_CRT_CONSTS_HPP
