#pragma once

// Per coefficient of a K = 1 slice, a ChaCha20 stream of the server's seed gives v, e0, e1 and the exact Gaussian flood
// g.

#include <cstddef>
#include <cstdint>

namespace cuda_gl {

inline constexpr size_t kGlSanitizeMaxLimbs = 8;
inline constexpr unsigned kGlSanitizeMaxLogSigma = 187;  // |g| < 32 sigma fits six 32-bit words

struct GLSanitizeLimb {
    uint32_t q = 0;
    uint32_t i_root = 0;
    int32_t* planes[3][2]{};  // v, e0 + g, e1 by part
};

struct GLSanitizeArgs {
    uint32_t seed[8]{};
    uint64_t nonce = 0;
    uint32_t log_sigma = 0;
    uint32_t limbs = 0;
    GLSanitizeLimb limb[kGlSanitizeMaxLimbs];
};

// v in {-1, 0, 1} with P(+-1) = 1/128 each, e0 and e1 centered binomial over 21 + 21 bits, g exact.
void gl_device_launch_sanitize_sample(const GLSanitizeArgs& args, size_t coefficients);

}  // namespace cuda_gl
