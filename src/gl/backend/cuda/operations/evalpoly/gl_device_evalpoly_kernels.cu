#include "operations/evalpoly/gl_device_evalpoly_kernels.hpp"

#include "math/modular/smod.cuh"
#include "math/ntt/gl_moddown_output.cuh"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"

namespace cuda_gl {
namespace {

constexpr int kThreads = 256;

template <bool Ingress>
__global__ void gl_mod1_part_kernel(
    const PartPlane* planes, size_t slice_elems,
    size_t y_extent, const unsigned* y_index) {
    GL_GRID_DEPENDENCY_WAIT();
    const auto plane = planes[blockIdx.y];
    const size_t y = *y_index;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < slice_elems * y_extent; i += stride)
        // Both sources load before the stores: an output may alias one.
        gl_moddown_output<Ingress>(plane, i, plane.second[i], y * slice_elems,
                                   Ingress ? plane.first[y * slice_elems + i] : 0);
}

__global__ void gl_reduce_full_y_kernel(
    GLArray<GLFullYReducePlane, kGlEvalpolyMaxPlanes> batch,
    size_t slice_elems,
    size_t y_count) {
    GL_GRID_DEPENDENCY_WAIT();
    const GLFullYReducePlane plane = batch[blockIdx.y];
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < slice_elems; i += stride) {
        int64_t sum = 0;
        for (size_t y = 0; y < y_count; ++y) sum += plane.src[y * slice_elems + i];
        // n <= 256 int32 inputs give |sum| <= 2^39; the two reductions cancel their Montgomery factors.
        plane.dst[i] = smul(smred(sum, plane.q, plane.q_inv), plane.r2, plane.q, plane.q_inv);
    }
}

__global__ void gl_mod1_advance_y_kernel(unsigned* y_index,
                                         unsigned y_extent) {
    GL_GRID_DEPENDENCY_WAIT();
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *y_index += y_extent;
}

__global__ void gl_write_replay_table_kernel(__grid_constant__ const GLReplayTableChunk chunk,
                                             unsigned char* dst, size_t bytes) {
    GL_GRID_DEPENDENCY_WAIT();
    for (size_t i = threadIdx.x; i < bytes; i += blockDim.x) dst[i] = chunk.bytes[i];
}
}  // namespace

void launch_mod1_part(bool ingress, const PartPlane* planes, size_t count, size_t slice_elems,
                      size_t y_extent, const unsigned* y_index) {
    const dim3 grid(gl_device_plane_blocks(slice_elems * y_extent), static_cast<unsigned>(count));
    if (ingress) gl_mod1_part_kernel<true><<<grid, kThreads>>>(planes, slice_elems, y_extent, y_index);
    else gl_mod1_part_kernel<false><<<grid, kThreads>>>(planes, slice_elems, y_extent, y_index);
    GL_CUDA_CHECK(cudaGetLastError());
}

void launch_reduce_full_y(const GLArray<GLFullYReducePlane, kGlEvalpolyMaxPlanes>& batch,
                          size_t count, size_t slice_elems, size_t y_count) {
    gl_reduce_full_y_kernel<<<dim3(gl_device_plane_blocks(slice_elems), static_cast<unsigned>(count)),
        kThreads>>>(batch, slice_elems, y_count);
    GL_CUDA_CHECK(cudaGetLastError());
}

void launch_mod1_advance_y(unsigned* y_index, unsigned y_extent) {
    gl_mod1_advance_y_kernel<<<1, 1>>>(y_index, y_extent);
    GL_CUDA_CHECK(cudaGetLastError());
}

void launch_write_replay_table(const GLReplayTableChunk& chunk, unsigned char* dst, size_t bytes) {
    gl_write_replay_table_kernel<<<1, 256>>>(chunk, dst, bytes);
}

}  // namespace cuda_gl
