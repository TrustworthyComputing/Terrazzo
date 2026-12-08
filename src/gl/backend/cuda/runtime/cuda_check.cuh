#ifndef CUDA_GL_NTT_CUDA_CHECK_CUH
#define CUDA_GL_NTT_CUDA_CHECK_CUH

#include <cstddef>
#include <cuda_runtime_api.h>

[[noreturn]] void gl_cuda_fail(cudaError_t error, const char* file, int line);

[[noreturn]] void gl_device_fail(const char* message);
inline void gl_device_check(bool valid, const char* message) {
    if (!valid) gl_device_fail(message);
}

int gl_device_sm_count();
// Raises a kernel's dynamic shared memory limit to bytes; repeated calls are free.
void gl_device_smem_optin(const void* kernel, size_t bytes);
template <class Kernel>
void gl_device_smem_optin(Kernel* kernel, size_t bytes) {
    gl_device_smem_optin(reinterpret_cast<const void*>(kernel), bytes);
}

#define GL_CUDA_CHECK(expr)                                                     \
    do {                                                                        \
        const cudaError_t gl_cuda_err_ = (expr);                                \
        if (gl_cuda_err_ != cudaSuccess) gl_cuda_fail(gl_cuda_err_, __FILE__, __LINE__); \
    } while (0)

#define GL_CUDA_CHECK_LAST() GL_CUDA_CHECK(cudaGetLastError())

// First statement of every kernel a captured graph can hold: waits until its predecessor's writes are visible.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define GL_GRID_DEPENDENCY_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#else
#define GL_GRID_DEPENDENCY_WAIT()
#endif

#endif
