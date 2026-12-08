#ifndef CUDA_GL_NTT_CMEM_CUH
#define CUDA_GL_NTT_CMEM_CUH

#include <cstdint>

namespace cuda_gl {

struct GLCmemBlock {
    uint16_t gen_pow[256];
    uint16_t inv_gen_pow[256];
};

constexpr GLCmemBlock gl_make_ntt_cmem() {
    GLCmemBlock block{};
    unsigned forward = 1, inverse = 1;
    for (int i = 0; i < 256; ++i) {
        block.gen_pow[i] = static_cast<uint16_t>(forward);
        block.inv_gen_pow[i] = static_cast<uint16_t>(inverse);
        forward = forward * 3 % 257;
        inverse = inverse * 86 % 257;  // 3^-1 mod 257
    }
    return block;
}

inline constexpr GLCmemBlock kGlNttCmem = gl_make_ntt_cmem();

#if defined(__CUDACC__)
static __constant__ constexpr GLCmemBlock g_ntt_cmem = kGlNttCmem;
#endif

}

#endif
