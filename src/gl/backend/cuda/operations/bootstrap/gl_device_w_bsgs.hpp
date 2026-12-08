#ifndef CUDA_GL_DEVICE_W_BSGS_HPP
#define CUDA_GL_DEVICE_W_BSGS_HPP

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "gl/ciphertext/gl_ciphertext.hpp"

namespace cuda_gl {

class GLDeviceContext;
struct GLDeviceCiphertext;
class GLWScalarDiagonals;
struct GLKeyswitchRescaleTail;

std::unique_ptr<GLWScalarDiagonals> gl_device_build_w_scalar_diagonals(
    GLDeviceContext& ctx, size_t level, long double scale, bool forward, bool conjugated = false);

void gl_device_run_w_bsgs(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& ciphertext,
    size_t y_extent,
    const GLWScalarDiagonals& diagonals,
    const GLKeyswitchRescaleTail* fused_tail = nullptr,
    GLDomain output = GLDomain::EvalXW, bool input_eval_xw = false);

}  // namespace cuda_gl

#endif  // CUDA_GL_DEVICE_W_BSGS_HPP
