#include "runtime/gl_device_plane_ops.hpp"

#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"
#include "math/modular/smod.cuh"
#include "math/ntt/ntt_tables.hpp"

namespace cuda_gl {
namespace {

constexpr int kThreads = 256;
constexpr int kTransposeTile = 32;
constexpr int kTransposeRows = 8;

template <bool UPLOAD>
__global__ void transfer_transpose_kernel(
    const void* __restrict__ source, void* __restrict__ destination,
    size_t n, size_t phi, GLSModConst modulus) {
    GL_GRID_DEPENDENCY_WAIT();
    __shared__ uint32_t tile[kTransposeTile][kTransposeTile + 1];
    const size_t rows = UPLOAD ? n : phi;
    const size_t columns = UPLOAD ? phi : n;
    const size_t y = blockIdx.z;
    const size_t column = blockIdx.x * kTransposeTile + threadIdx.x;
    for (int offset = 0; offset < kTransposeTile; offset += kTransposeRows) {
        const size_t row = blockIdx.y * kTransposeTile + threadIdx.y + offset;
        if (row < rows && column < columns) {
            uint32_t value = static_cast<const uint32_t*>(source)[(y * rows + row) * columns + column];
            if constexpr (UPLOAD) {
                const int32_t centered = value > static_cast<uint32_t>(modulus.q >> 1)
                    ? static_cast<int32_t>(value - static_cast<uint32_t>(modulus.q))
                    : static_cast<int32_t>(value);
                value = static_cast<uint32_t>(to_mont(centered, modulus));
            } else {
                const int32_t centered = from_mont(
                    cnorm(static_cast<int32_t>(value), modulus.q), modulus);
                value = static_cast<uint32_t>(
                    centered < 0 ? centered + modulus.q : centered);
            }
            tile[threadIdx.y + offset][threadIdx.x] = value;
        }
    }
    __syncthreads();
    const size_t output_row = blockIdx.y * kTransposeTile + threadIdx.x;
    for (int offset = 0; offset < kTransposeTile; offset += kTransposeRows) {
        const size_t output_column =
            blockIdx.x * kTransposeTile + threadIdx.y + offset;
        if (output_row < rows && output_column < columns)
            static_cast<uint32_t*>(destination)[(y * columns + output_column) * rows + output_row] =
                tile[threadIdx.x][threadIdx.y + offset];
    }
}

constexpr size_t kMaxPlanesPerLaunch = 256;

__global__ void gl_copy_planes_kernel(__grid_constant__ const GLArray<GLPlaneCopy, kMaxPlanesPerLaunch> batch,
                                      size_t count) {
    GL_GRID_DEPENDENCY_WAIT();
    const GLPlaneCopy plane = batch[blockIdx.y];
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        plane.dst[i] = plane.src[i];
    }
}

__global__ void gl_zero_planes_kernel(__grid_constant__ const GLArray<int32_t*, kMaxPlanesPerLaunch> batch,
                                      size_t count) {
    GL_GRID_DEPENDENCY_WAIT();
    int32_t* const dst = batch[blockIdx.y];
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        dst[i] = 0;
    }
}

__global__ void gl_tile_copy_kernel(
    const GLPlaneCopy* planes, size_t slice_elems, size_t y_extent,
    const unsigned* y_index, bool full_is_source) {
    GL_GRID_DEPENDENCY_WAIT();
    const GLPlaneCopy plane = planes[blockIdx.y];
    const size_t full_base = *y_index * slice_elems;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < slice_elems * y_extent; i += stride) {
        if (full_is_source) plane.dst[i] = plane.src[full_base + i];
        else plane.dst[full_base + i] = plane.src[i];
    }
}

}

void gl_device_transfer_transpose(bool upload, const void* source, void* destination, size_t n, size_t phi,
                                  size_t y_count, uint64_t q) {
    const dim3 block(kTransposeTile, kTransposeRows);
    const auto blocks = [](size_t count, size_t width) {
        return static_cast<unsigned>((count + width - 1) / width);
    };
    const dim3 grid(blocks(upload ? phi : n, kTransposeTile), blocks(upload ? n : phi, kTransposeTile),
                    static_cast<unsigned>(y_count));
    const GLSModConst modulus = gl_make_smod_const(q);
    if (upload) transfer_transpose_kernel<true><<<grid, block>>>(source, destination, n, phi, modulus);
    else transfer_transpose_kernel<false><<<grid, block>>>(source, destination, n, phi, modulus);
}

void gl_device_copy_tile(const GLPlaneCopy* planes, size_t count, size_t slice_elems, size_t y_extent,
                         const unsigned* y_index, bool full_is_source) {
    const size_t elems = slice_elems * y_extent;
    gl_tile_copy_kernel<<<
        dim3(gl_device_plane_blocks(elems), static_cast<unsigned>(count)), kThreads>>>(
        planes, slice_elems, y_extent, y_index, full_is_source);
    GL_CUDA_CHECK(cudaGetLastError());
}

void gl_device_copy_planes(const std::vector<GLPlaneCopy>& planes, size_t plane_elems) {
    if (planes.empty()) return;
    gl_device_for_each_batch<GLPlaneCopy, kMaxPlanesPerLaunch>(
        planes, [&](const auto& batch, int take) {
            gl_copy_planes_kernel<<<dim3(gl_device_plane_blocks(plane_elems), take), kThreads>>>(batch, plane_elems);
        });
    GL_CUDA_CHECK_LAST();
}

void gl_device_zero_planes(const std::vector<int32_t*>& planes,
                           size_t plane_elems) {
    if (planes.empty()) return;
    gl_device_for_each_batch<int32_t*, kMaxPlanesPerLaunch>(
        planes, [&](const auto& batch, int take) {
            gl_zero_planes_kernel<<<dim3(gl_device_plane_blocks(plane_elems), take), kThreads>>>(batch, plane_elems);
        });
    GL_CUDA_CHECK_LAST();
}

}
