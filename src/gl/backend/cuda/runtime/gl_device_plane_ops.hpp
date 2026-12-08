#ifndef CUDA_GL_DEVICE_PLANE_OPS_HPP
#define CUDA_GL_DEVICE_PLANE_OPS_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime_api.h>

namespace cuda_gl {

struct GLPlaneCopy {
    int32_t* dst = nullptr;
    const int32_t* src = nullptr;
};

void gl_device_copy_planes(const std::vector<GLPlaneCopy>& planes, size_t plane_elems);

void gl_device_zero_planes(const std::vector<int32_t*>& planes,
                           size_t plane_elems);

void gl_device_transfer_transpose(bool upload, const void* source, void* destination, size_t n, size_t phi,
                                  size_t y_count, uint64_t q);

void gl_device_copy_tile(const GLPlaneCopy* planes, size_t count, size_t slice_elems,
    size_t extent, const unsigned* y_index, bool full_is_source);

}

#endif
