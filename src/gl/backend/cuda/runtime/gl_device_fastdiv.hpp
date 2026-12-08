#ifndef CUDA_GL_DEVICE_FASTDIV_HPP
#define CUDA_GL_DEVICE_FASTDIV_HPP

#include <cstdint>

#include "runtime/gl_device_require.hpp"

namespace cuda_gl {

// Exact x / d for every 32-bit x and fixed d >= 2 by one multiply-high (round-up method).
struct GLFastDiv {
    uint32_t d = 2, m = 0, s = 0;

    GLFastDiv() = default;
    explicit GLFastDiv(uint32_t divisor) : d(divisor) {
        gl_device_require(divisor >= 2, "GLFastDiv: divisor below 2");
        uint32_t l = 0;
        while ((uint64_t{1} << l) < divisor) ++l;
        m = static_cast<uint32_t>((uint64_t{1} << 32) * ((uint64_t{1} << l) - divisor) / divisor + 1);
        s = l - 1;
    }
#ifdef __CUDACC__
    __device__ __forceinline__ uint32_t div(uint32_t x) const {
        const uint32_t t = __umulhi(x, m);
        return (t + ((x - t) >> 1)) >> s;
    }
    __device__ __forceinline__ uint32_t mod(uint32_t x) const { return x - div(x) * d; }
#endif
};

}  // namespace cuda_gl

#endif
