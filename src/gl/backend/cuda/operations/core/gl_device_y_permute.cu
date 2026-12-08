#include "operations/core/gl_device_y_permute.hpp"

#include "math/modular/smod.cuh"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"
#include "runtime/gl_device_require.hpp"

namespace cuda_gl {
namespace {

constexpr size_t kMaxPlanesPerLaunch = 64;
constexpr int kThreads = 256;
constexpr int kLines = 32;
constexpr int kStride = kLines + 1;

template <class Visit>
__device__ void for_each_line_element(size_t lines, int n, Visit visit) {
    const size_t first = static_cast<size_t>(blockIdx.x) * kLines;
    for (int i = threadIdx.x; i < n * kLines; i += blockDim.x) {
        const int y = i / kLines;
        const int line = i % kLines;
        if (first + line < lines) visit(y, line, static_cast<size_t>(y) * lines + first + line);
    }
}

__global__ void gl_permute_y_kernel(
    __grid_constant__ const GLArray<GLYPermutePlane, kMaxPlanesPerLaunch> batch, size_t lines, int n) {
    GL_GRID_DEPENDENCY_WAIT();
    extern __shared__ int32_t shared[];
    int32_t* lut = shared;
    int32_t* factor = lut + n;
    int32_t* tile = factor + n;
    const GLYPermutePlane p = batch[blockIdx.y];
    for (int y = threadIdx.x; y < n; y += blockDim.x) {
        lut[y] = p.lut[y];
        factor[y] = p.factor[y];
    }
    for_each_line_element(lines, n, [&](int y, int line, size_t at) { tile[y * kStride + line] = p.plane[at]; });
    __syncthreads();
    for_each_line_element(lines, n, [&](int y, int line, size_t at) {
        const int32_t e = lut[y];
        const int32_t v = tile[(e & 0xffff) * kStride + line];
        const int kind = e >> 16;
        p.plane[at] = kind == 0 ? v : kind == 1 ? -v : smul(v, factor[y], p.q, p.q_inv);
    });
}

template <class Plane, class Kernel>
void permute(const std::vector<Plane>& planes, size_t plane_elems, size_t n, size_t shared_words, Kernel kernel) {
    gl_device_require(n != 0 && n <= 0xffff && plane_elems % n == 0, "Y permutation needs whole rows");
    const size_t lines = plane_elems / n;
    const auto blocks = static_cast<unsigned>((lines + kLines - 1) / kLines);
    const size_t shared = shared_words * sizeof(int32_t);
    gl_device_smem_optin(kernel, shared);
    gl_device_for_each_batch<Plane, kMaxPlanesPerLaunch>(planes, [&](auto& batch, int take) {
        kernel<<<dim3(blocks, take), kThreads, shared>>>(batch, lines, static_cast<int>(n));
    });
    GL_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void gl_device_permute_y_planes(const std::vector<GLYPermutePlane>& planes, size_t plane_elems, size_t n) {
    permute(planes, plane_elems, n, (2 + kStride) * n, gl_permute_y_kernel);
}

}  // namespace cuda_gl
