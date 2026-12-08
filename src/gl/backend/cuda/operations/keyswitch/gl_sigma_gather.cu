#include <cstddef>
#include <cstdint>

#include "math/modular/smod.cuh"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"
#include "runtime/gl_device_fastdiv.hpp"

namespace cuda_gl {
namespace {

constexpr int kThreads = 256;

template <bool Replay = false, bool Reflect = false>
__global__ void gl_sigma_gather_kernel(
    __grid_constant__ const GLArray<
        GLSigmaGatherPlanePair, kSigmaGatherBatchMaxPlanes> batch,
    const uint32_t* __restrict__ code_u,
    const uint32_t* __restrict__ code_v,
    size_t count, GLFastDiv line_count, size_t y_begin,
    const int32_t* const* replay_planes, const unsigned* replay_y,
    size_t replay_first, size_t replay_limbs, size_t n) {
    GL_GRID_DEPENDENCY_WAIT();
    GLSigmaGatherPlanePair pr = batch[blockIdx.y];
    if constexpr (Replay) {
        const size_t source = (blockIdx.y & 1u) * 2 * replay_limbs + 2 * (replay_first + blockIdx.y / 2);
        pr.src_u = replay_planes[source];
        pr.src_v = replay_planes[source + 1];
        y_begin = *replay_y;
    }
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const uint32_t y = line_count.div(static_cast<uint32_t>(i));
        const size_t line = i - size_t{y} * line_count.d, g = y_begin + y;
        const size_t base = (Reflect && g != 0 ? n - g : g) * line_count.d;
        const uint32_t cu = code_u[line], cv = code_v[line];
        int32_t out_u = ((cu & kSigmaPartBit) != 0u ? pr.src_v : pr.src_u)[base + (cu & kSigmaIndexMask)];
        int32_t out_v = ((cv & kSigmaPartBit) != 0u ? pr.src_v : pr.src_u)[base + (cv & kSigmaIndexMask)];
        if (Reflect && g != 0) {
            out_u = smul(out_u, pr.minus_i, pr.q, pr.q_inv);
            out_v = smul(out_v, pr.plus_i, pr.q, pr.q_inv);
        }
        pr.dst_u[i] = out_u;
        pr.dst_v[i] = out_v;
    }
}

}  // namespace

void launch_sigma_gather(const GLSigmaGatherPlanePair* pairs, size_t count, const uint32_t* code_u,
                         const uint32_t* code_v, size_t elems, size_t line_count, size_t y_begin,
                         const int32_t* const* replay_planes, const unsigned* replay_y, size_t replay_first,
                         size_t replay_limbs, size_t reflect_n) {
    gl_device_check(line_count >= 2 && elems < (size_t{1} << 32), "sigma gather: invalid geometry");
    GLArray<GLSigmaGatherPlanePair, kSigmaGatherBatchMaxPlanes> batch{};
    for (size_t i = 0; i < count; ++i) batch[i] = pairs[i];
    const dim3 grid(gl_device_blocks(elems, 4096), static_cast<unsigned>(count));
    const auto gather = replay_planes ? gl_sigma_gather_kernel<true>
        : reflect_n ? gl_sigma_gather_kernel<false, true> : gl_sigma_gather_kernel<false>;
    gather<<<grid, kThreads>>>(batch, code_u, code_v, elems, GLFastDiv(static_cast<uint32_t>(line_count)), y_begin, replay_planes, replay_y,
                               replay_first, replay_limbs, reflect_n);
    GL_CUDA_CHECK_LAST();
}

}  // namespace cuda_gl
