#ifndef CUDA_GL_W127_TENSOR_HPP
#define CUDA_GL_W127_TENSOR_HPP

#include <cstdint>
#include <vector>

#include "math/ntt/cuda_gl_ntt_api.hpp"

namespace cuda_gl {

// p = 127 W transform on int8 tensor cores: Rader's length-126 cyclic convolution splits into circulant and negacyclic
// 63 x 63 blocks.

std::vector<uint32_t> gl_w127_table(uint32_t q, uint32_t zeta, uint32_t scale = 1);

void gl_device_ntt_w127(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                        std::span<const GLModDownEpilogue> finish = {}, bool no_acc = false);
void gl_device_ntt_w127(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                        std::span<const GLAffineRescalePlane> affine);
void gl_device_ntt_w127(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                        std::span<const GLWProductSource> products, uint32_t rhs_y_mask);
void gl_device_ntt_w127_pairs(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                              std::span<const GLModDownEpilogue> finish);

}  // namespace cuda_gl

#endif
