#pragma once

#include <cstddef>
#include <cstdint>

namespace cuda_gl {
class GLDeviceContext;
struct GLDeviceCiphertext;

// High-precision noise cleaning (Li, Hong and Wei, ePrint 2026/2675); returns the sanitize bound.
double gl_device_clean_bits(GLDeviceContext& ctx, GLDeviceCiphertext& ct, double input_bound, size_t output_level,
                            size_t sd_bits);
// Flood, then round (Passelegue and Stehle): a public-key zero encryption plus ChaCha20 noise, then a rescale onto
// output_level.
void gl_device_sanitize(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLDeviceCiphertext& public_key,
                        const uint32_t (&seed)[8], uint64_t nonce, double coefficient_bound, size_t sd_bits,
                        size_t output_level);

}  // namespace cuda_gl
