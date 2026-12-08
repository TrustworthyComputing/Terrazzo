#include "math/elementwise/gl_elementwise_kernels.cuh"

namespace cuda_gl {
namespace {
constexpr size_t kMaxTensorPlanes = 128;

template <size_t Cap, class Plane, class Kernel, class... Args>
void launch_planes(Kernel kernel, const std::vector<Plane>& planes, unsigned blocks, cudaStream_t stream,
                   Args... args) {
    gl_device_for_each_batch<Plane, Cap>(planes, [&](const auto& batch, int take) {
        kernel<<<dim3(blocks, static_cast<unsigned>(take)), kElementwiseThreads, 0, stream>>>(batch, args...);
    });
    GL_CUDA_CHECK_LAST();
}

template <bool Streaming, int Unit = 0, int Broadcast = 0>
__global__ void linear_kernel(
    __grid_constant__ const GLArray<GLLinearPlane, kMaxElementwisePlanes> batch,
    size_t count, GLBroadcast broadcast) {
    GL_GRID_DEPENDENCY_WAIT();
    const auto p = batch[blockIdx.y];
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        if constexpr (Unit) {
            // Lazy inputs are centered first: a +- b fits int32 for q < 2^31.
            const int32_t a = p.add ? cnorm(p.dst[i], p.coeff.q) : 0;
            const int32_t b = cnorm(p.src[0][broadcast_index<Broadcast>(i, broadcast)], p.coeff.q);
            p.dst[i] = cnorm(a + Unit * b, p.coeff.q);
        } else {
            const int32_t value = affine_sum<Streaming>(p.src, p.coeff, i, p.add ? p.dst[i] : 0);
            p.dst[i] = sadd_mod(value, p.coeff.constant, p.coeff.q);
        }
    }
}
}  // namespace

void launch_degree2_product(const std::vector<GLDegree2Plane>& planes, size_t count, bool square) {
    launch_planes<kMaxElementwisePlanes>(degree2_product_kernel<false, kMaxElementwisePlanes>, planes,
                                         gl_device_blocks(count, kElementwiseMaxBlocks), nullptr, count, square);
}

void launch_linear(const std::vector<GLLinearPlane>& planes, size_t count, bool streaming, cudaStream_t stream) {
    launch_planes<kMaxElementwisePlanes>(streaming ? linear_kernel<true> : linear_kernel<false>, planes,
                                         static_cast<unsigned>(gl_device_plane_blocks(count)), stream, count,
                                         GLBroadcast{});
}

void launch_add(const std::vector<GLLinearPlane>& planes, size_t count, bool subtract, GLBroadcast broadcast) {
    const int mode = broadcast.mode;
    gl_device_check(!subtract || mode == 0 || mode == 3, "elementwise: a subtraction broadcasts only a slice");
    const auto kernel = subtract ? (mode ? linear_kernel<false, -1, 3> : linear_kernel<false, -1>)
        : mode == 1 ? linear_kernel<false, 1, 1> : mode == 2 ? linear_kernel<false, 1, 2>
        : mode == 3 ? linear_kernel<false, 1, 3> : linear_kernel<false, 1>;
    launch_planes<kMaxElementwisePlanes>(kernel, planes,
                                         static_cast<unsigned>(gl_device_plane_blocks(count)), nullptr, count, broadcast);
}

void launch_tensor_affine(const std::vector<GLTensorPlane>& planes, size_t count) {
    launch_planes<kMaxTensorPlanes>(degree2_product_kernel<true, kMaxTensorPlanes>, planes,
                                    static_cast<unsigned>(gl_device_plane_blocks(count)), nullptr, count, false);
}

void launch_pointwise_mul(const std::vector<GLPointwiseMulPlane>& planes, size_t count, GLBroadcast broadcast) {
    const int mode = broadcast.mode;
    launch_planes<kMaxPointwiseMulPlanes>(mode == 1 ? pointwise_mul_kernel<1> : mode ? pointwise_mul_kernel<2> : pointwise_mul_kernel<0>, planes, gl_device_blocks(count, kPointwiseMulMaxBlocks),
                                          nullptr, count, broadcast);
}

}  // namespace cuda_gl
