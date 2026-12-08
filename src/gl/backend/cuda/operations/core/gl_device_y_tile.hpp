#ifndef CUDA_GL_DEVICE_Y_TILE_HPP
#define CUDA_GL_DEVICE_Y_TILE_HPP

#include <cstddef>
#include <vector>
#include "runtime/gl_device_plane_ops.hpp"

namespace cuda_gl {

class GLDeviceContext;
struct GLDeviceCiphertext;
struct GLCiphertextMetadata;

// Every plane aliases the full one at y * n * phi, so tile operations work in place.
GLDeviceCiphertext gl_device_y_tile_view(const GLDeviceCiphertext& ct, size_t y, size_t extent);

GLDeviceCiphertext gl_device_allocate_y_slice_like(GLDeviceContext& ctx, const GLDeviceCiphertext& src,
    size_t extent, bool active_only = false);
std::vector<GLPlaneCopy> gl_device_tile_egress(GLDeviceContext& ctx, GLDeviceCiphertext& full, const GLDeviceCiphertext& tile);
void gl_device_finish_tiles(GLDeviceCiphertext& full, const GLCiphertextMetadata& output);

}  // namespace cuda_gl

#endif  // CUDA_GL_DEVICE_Y_TILE_HPP
