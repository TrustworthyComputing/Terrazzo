#include "runtime/gl_device_benchmark.hpp"

#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_memory.hpp"

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <cstdint>

bool gl_device_small_l2() {
    static const bool small = [] {
        int l2 = 0;
        return cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0) == cudaSuccess && l2 < 64'000'000;
    }();
    return small;
}

namespace cuda_gl {
namespace {

__global__ void preheat_compute(uint32_t* words, size_t count, uint32_t nonce) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
    if (index >= count) return;
    uint32_t x0 = words[index] ^ nonce;
    uint32_t x1 = x0 ^ 0x9e3779b9u;
    uint32_t x2 = x0 ^ 0x243f6a88u;
    uint32_t x3 = x0 ^ 0xb7e15162u;
#pragma unroll 1
    for (int round = 0; round < 4096; ++round) {
        x0 = x0 * 1664525u + x1;
        x1 = x1 * 22695477u + x2;
        x2 = x2 * 1103515245u + x3;
        x3 = x3 * 214013u + x0;
    }
    words[index] = x0 ^ x1 ^ x2 ^ x3;
}

}

void gl_device_benchmark_preheat() {
    constexpr size_t bytes = size_t{128} << 20;
    const GLDeviceBuffer first_owner =
        gl_device_make_buffer(bytes, cudaStreamPerThread);
    const GLDeviceBuffer second_owner =
        gl_device_make_buffer(bytes, cudaStreamPerThread);
    void* first = first_owner.get();
    void* second = second_owner.get();

    const double memory_ms = 200.0;  // the memory clock settles within ~150 ms of load
    const auto memory_begin = std::chrono::steady_clock::now();
    do {
        for (int iteration = 0; iteration < 16; ++iteration) {
            GL_CUDA_CHECK(cudaMemcpyAsync(
                first, second, bytes, cudaMemcpyDeviceToDevice));
            GL_CUDA_CHECK(cudaMemcpyAsync(
                second, first, bytes, cudaMemcpyDeviceToDevice));
        }
        GL_CUDA_CHECK(cudaDeviceSynchronize());
    } while (std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - memory_begin).count() <
             memory_ms);

    const unsigned blocks = static_cast<unsigned>(gl_device_sm_count() * 8);
    const size_t words = static_cast<size_t>(blocks) * 256;
    const double compute_ms = 100.0;
    const auto compute_begin = std::chrono::steady_clock::now();
    uint32_t nonce = 1;
    do {
        preheat_compute<<<blocks, 256>>>(
            static_cast<uint32_t*>(first), words, nonce++);
        GL_CUDA_CHECK_LAST();
        GL_CUDA_CHECK(cudaDeviceSynchronize());
    } while (std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - compute_begin).count() <
             compute_ms);

}

}
