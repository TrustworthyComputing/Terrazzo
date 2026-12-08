#include "runtime/cuda_check.cuh"

#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

void gl_cuda_fail(cudaError_t error, const char* file, int line) {
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(error) + " at " + file + ":" +
                             std::to_string(line));
}

void gl_device_fail(const char* message) {
    throw std::invalid_argument(message);
}

int gl_device_sm_count() {
    static const int sms = [] {
        int device = 0, count = 0;
        GL_CUDA_CHECK(cudaGetDevice(&device));
        GL_CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        return count;
    }();
    return sms;
}

void gl_device_smem_optin(const void* kernel, size_t bytes) {
    static std::mutex mutex;
    static std::unordered_map<const void*, size_t> raised;
    const std::lock_guard lock(mutex);
    size_t& limit = raised[kernel];
    if (bytes <= limit) return;
    GL_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    limit = bytes;
}
