#include <cstddef>
#include <cstdint>

#include "math/crt/gl_shadow_crt.cuh"
#include "math/modular/smod.cuh"
#include "math/ntt/gl_ntt_device_tables.hpp"
#include "math/ntt/gl_ntt_plane_args.hpp"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "operations/keyswitch/gl_keyswitch_device.cuh"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_batch.cuh"

namespace cuda_gl {
namespace {

constexpr size_t kFoldBatch = 8;
__global__ void sprout_fold_kernel(__grid_constant__ const GLArray<GLSproutFoldArgs, kFoldBatch> batch,
    const GLModUpDst* destinations, const GLLimbTables* limbs, size_t elems) {
    GL_GRID_DEPENDENCY_WAIT();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= elems) {
        return;
    }
    const GLSproutFoldArgs& args = batch[blockIdx.y];
    const int2 g = gl_shadow_scale_pair(gl_sprout_fold_element(args.sh_u, args.sh_v, args.fc, idx), args.scale,
                                        args.fc.mask);
    store_shadow_split(g, args.relift_u, args.relift_v, args.relift_count, idx, destinations, limbs);
}

constexpr int kThreads = 256;

}  // namespace

void launch_sprout_fold(const GLSproutFoldArgs* args, size_t count, const GLModUpDst* destinations,
    const GLLimbTables* limbs, size_t elems, cudaStream_t stream) {
    gl_device_for_each_batch<GLSproutFoldArgs, kFoldBatch>({args, count}, [&](const auto& batch, int take) {
        sprout_fold_kernel<<<dim3(static_cast<unsigned>(gl_device_blocks(elems)), static_cast<unsigned>(take)),
                             kThreads, 0, stream>>>(batch, destinations, limbs, elems);
        GL_CUDA_CHECK_LAST();
    });
}

}  // namespace cuda_gl
