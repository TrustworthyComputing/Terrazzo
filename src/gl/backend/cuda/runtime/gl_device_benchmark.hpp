#ifndef CUDA_GL_DEVICE_BENCHMARK_HPP
#define CUDA_GL_DEVICE_BENCHMARK_HPP

#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_memory.hpp"

#include <algorithm>
#include <chrono>
#include <functional>

namespace cuda_gl {

void gl_device_benchmark_preheat();

// Captures body into graph, preheats, and returns the host-clock mean of 10 replays after a first one. The CPU only
// launches the graph, so the time is the GPU's alone, whatever the host.
inline double gl_device_benchmark_replay_ms(GLGraph& graph, const std::function<void()>& body) {
    // The probe comes from the pool: the device's free memory plus the pool's idle reservation, within its cap.
    size_t free = 0, total = 0;
    GL_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    const GLMemoryPoolSnapshot pool = gl_device_memory_pool_snapshot();
    const size_t available = pool.supported ? std::min(free + pool.reserved_bytes - pool.used_bytes,
                                                       pool.cap_bytes - pool.used_bytes) : free;
    graph.capture(body, available / 4 * 3);
    gl_device_benchmark_preheat();
    double sum = 0;
    for (int call = 0; call < 11; ++call) {
        const auto start = std::chrono::steady_clock::now();
        graph.launch();
        GL_CUDA_CHECK(cudaDeviceSynchronize());
        if (call) sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    return sum / 10;
}

}

#endif
