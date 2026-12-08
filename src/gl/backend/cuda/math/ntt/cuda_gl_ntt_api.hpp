#ifndef CUDA_GL_NTT_API_HPP
#define CUDA_GL_NTT_API_HPP

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <span>
#include <type_traits>
#include <vector>

#include <cuda_runtime_api.h>
#include "runtime/gl_device_array.hpp"

#include "math/ntt/gl_ntt_plane_args.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

namespace cuda_gl {

inline uint32_t gl_tile_repeat_y_mask(size_t output_y_extent, size_t source_y_extent) {
    if (source_y_extent == 0 || source_y_extent == output_y_extent) return ~uint32_t{0};
    if (output_y_extent == 0 || source_y_extent > output_y_extent || output_y_extent % source_y_extent != 0 ||
        (source_y_extent & (source_y_extent - 1)) != 0)
        throw std::invalid_argument("cuda_gl: tile broadcast extent must be a power of two dividing the output");
    return static_cast<uint32_t>(source_y_extent - 1);
}

enum class GLNTTDirection : int {
    kForward = 0,
    kInverse = 1,
};

enum class GLAxis { X, W, Y };

struct GLNTTLaunch {
    std::vector<GLPlaneRef> planes;
    GLNTTDirection dir = GLNTTDirection::kForward;
    cudaStream_t stream = nullptr;
    const uint8_t* diagonals = nullptr;
};

void gl_device_ntt_y(const GLNTTLaunch& launch, const GLNTTTables& tables);

void gl_device_galois_transpose(const GLNTTLaunch& launch, const GLNTTTables& tables, int evaluated_axes = 0,
                                bool normalize = true, std::span<int32_t> scratch = {});

void gl_device_ntt_x_slice(const GLNTTLaunch& launch,
                           const GLNTTTables& tables,
                           size_t tile_extent);
void gl_device_ntt_x_pairs(const GLXPair* pairs, size_t count, size_t lines, bool finish,
                           const GLLimbTables* limbs, cudaStream_t stream, size_t n);

struct GLWProductSource {
    const int32_t* lhs = nullptr;
    const int32_t* rhs = nullptr;
    int32_t factor_mont = 0;
};
inline constexpr size_t kGlAffineRescaleMaxTerms = 16;
struct GLAffineRescalePlane : GLModDownEpilogue {
    const int32_t* sources[kGlAffineRescaleMaxTerms]{};
    int32_t scalars[kGlAffineRescaleMaxTerms]{}, constant = 0;
    unsigned terms = 0;
};

// The forward accepts [-q, q) and stores centered residues, fusing the ModDown, affine and product finishes.
void gl_device_ntt_w(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent);
void gl_device_ntt_w(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                     std::span<const GLModDownEpilogue> finish, bool no_acc = false);
void gl_device_ntt_w(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                     std::span<const GLAffineRescalePlane> affine);
void gl_device_ntt_w(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                     std::span<const GLWProductSource> products, uint32_t rhs_y_mask = ~uint32_t{0});
void gl_device_ntt_w_pairs(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                           std::span<const GLModDownEpilogue> finish);

inline void gl_device_ntt(const GLNTTLaunch& launch,
                          const GLNTTTables& tables,
                          GLAxis axis, size_t y_extent) {
    if (y_extent == 0 || y_extent > tables.n() ||
        (axis == GLAxis::Y && y_extent != tables.n())) {
        throw std::invalid_argument("NTT: extent does not match the axis");
    }
    switch (axis) {
    case GLAxis::X:
        gl_device_ntt_x_slice(launch, tables, y_extent);
        break;
    case GLAxis::W:
        gl_device_ntt_w(launch, tables, y_extent);
        break;
    case GLAxis::Y:
        gl_device_ntt_y(launch, tables);
        break;
    default:
        throw std::invalid_argument("NTT: invalid axis");
    }
}

}

#endif
