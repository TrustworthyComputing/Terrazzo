#pragma once
#include "math/ntt/gl_ntt_plane_args.hpp"
#include "math/modular/smod.cuh"
namespace cuda_gl {
template <bool Split>
__device__ __forceinline__ void gl_moddown_output(const GLModDownOutput& p, size_t at, int32_t value, size_t y_offset, int32_t original = 0) {
    const size_t full = y_offset + at;
    if constexpr (Split) {
        p.output[at] = cnorm(cnorm(original + value, p.q) + p.offset, p.q);
        if (p.imag_output) p.imag_output[at] = cnorm(
            smul(original - value, p.scalar, p.q, p.q_inv) + p.offset, p.q);
    } else {
        p.output[full] = cnorm(p.first[at] + smul(value, p.scalar, p.q, p.q_inv), p.q);
    }
}
}
