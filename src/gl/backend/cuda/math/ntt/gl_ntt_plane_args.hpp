#ifndef CUDA_GL_NTT_PLANE_ARGS_HPP
#define CUDA_GL_NTT_PLANE_ARGS_HPP

#include <cstdint>
#include <cstddef>

namespace cuda_gl {

struct GLPlaneRef {
    int32_t* ptr = nullptr;
    uint32_t limb = 0;
    uint32_t part = 0;
    const int32_t* input = nullptr;
};

struct GLModDownOutput {
    const int32_t* first = nullptr;
    const int32_t* second = nullptr;
    int32_t* output = nullptr;
    int32_t* imag_output = nullptr;
    int32_t scalar = 0, q = 0;
    uint32_t q_inv = 0;
    int32_t offset = 0;
    const unsigned* y_index = nullptr;
    size_t slice_elems = 0;
};

// out = m * (acc - W(correction)) + n * old_out; a null out transforms correction in place.
struct GLModDownEpilogue {
    const int32_t* acc = nullptr;
    int32_t* out = nullptr;
    int32_t m_mont = 0;
    int32_t n_mont = 0;
    const GLModDownOutput* output = nullptr;
};

struct GLModUpDst {
    uint32_t limb;
    uint32_t p;
    uint64_t barrett_m;  // floor(2^64 / p_j), the Barrett constant
    int32_t i_root;  // i_root mod p_j, centered Montgomery
    int32_t r2;  // 2^64 mod p_j, centered
};

// Resplit: u = re + i im, v = re - i im; ModDown finish: out = m (acc - X(conv)) + n old.
struct GLXPair {
    int32_t* re = nullptr;
    int32_t* im = nullptr;
    const int32_t* acc_u = nullptr;
    const int32_t* acc_v = nullptr;
    int32_t* out_u = nullptr;
    int32_t* out_v = nullptr;
    const GLModUpDst* dst = nullptr;
    uint32_t target = 0;
    uint32_t limb = 0;
    int32_t m_mont = 0;
    int32_t n_mont = 0;
    const GLModDownOutput* output_u = nullptr;
    const GLModDownOutput* output_v = nullptr;
};
inline constexpr int kGlXPairMaxPairs = 48;
inline constexpr int kGlXPairWidePairs = 160;

}  // namespace cuda_gl

#endif  // CUDA_GL_NTT_PLANE_ARGS_HPP
