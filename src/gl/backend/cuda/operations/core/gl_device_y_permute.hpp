#pragma once

// In-place gather along Y: the key-free rotation Y -> Y^(5^k).

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cuda_gl {

// lut[y] = source | kind << 16: kind 0 copies, 1 negates, 2 multiplies by factor[y].
struct GLYPermutePlane {
    int32_t* plane;
    const int32_t* lut;
    const int32_t* factor;
    int32_t q;
    uint32_t q_inv;
};

void gl_device_permute_y_planes(const std::vector<GLYPermutePlane>& planes, size_t plane_elems, size_t n);

}  // namespace cuda_gl
