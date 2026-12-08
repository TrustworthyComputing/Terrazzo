#pragma once
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "operations/bootstrap/gl_modraise.cuh"
namespace cuda_gl {
struct GLSliceXTarget {
    const int32_t* a = nullptr;
    const int32_t* b = nullptr;  // already times the switch's direct factor
    const int32_t* key = nullptr;
    const int32_t* weights = nullptr;
    const uint8_t* maps = nullptr;
    int32_t* out_b = nullptr;
    int32_t* out_a = nullptr;
    uint32_t limb = 0, seed_elem = 0;
};
void launch_slice_x(const GLSliceXTarget* targets, size_t count, const GLKeySeedArgs& seed,
                    const GLLimbTables* limbs, size_t n, size_t phi);
void launch_slice_lift(const GLModRaiseBase& base, int comp, const GLCtSFinishTarget* targets,
                       size_t count, const GLLimbTables* limbs, size_t plane);
}
