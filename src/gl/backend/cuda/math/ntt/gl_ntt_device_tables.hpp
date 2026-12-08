#ifndef CUDA_GL_NTT_DEVICE_TABLES_HPP
#define CUDA_GL_NTT_DEVICE_TABLES_HPP

#include <cstdint>

#include "math/modular/smod.cuh"

namespace cuda_gl {

struct GLXTables {
    const int32_t* fwd = nullptr;
    const int32_t* inv = nullptr;
    const int32_t* inv_scaled = nullptr;
    int32_t n_inv = 0;
    int32_t final_psi = 0;
    int32_t final_psi_n_inv = 0;
};

struct GLShoup {
    uint32_t value = 0;
    uint32_t quotient = 0;
};

struct GLRaderTables {
    const GLShoup* conv_fwd_shoup = nullptr;
    const GLShoup* conv_inv_shoup = nullptr;
    const GLShoup* khat_fwd_shoup = nullptr;
    const GLShoup* khat_inv_shoup = nullptr;
    GLShoup inv_p_shoup{};
    GLShoup neg_inv_conv_len_shoup{};
};

struct GLLimbTables {
    GLSModConst smod{};
    GLXTables x_plus{};
    GLXTables x_minus{};
    GLRaderTables rader{};  // p = 257
    const uint32_t* w127_fwd = nullptr;  // p = 127: forward and inverse block tables
    const uint32_t* w127_inv = nullptr;
    int32_t i_root = 0;  // i mod q, centered Montgomery (the resplit root)
};

}  // namespace cuda_gl

#endif  // CUDA_GL_NTT_DEVICE_TABLES_HPP
