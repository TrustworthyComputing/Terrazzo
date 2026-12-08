#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>
#include "math/ntt/gl_ntt_device_tables.hpp"
#include "runtime/gl_device_array.hpp"

namespace cuda_gl {

struct GLMatmulPlane {
    int32_t* out = nullptr;
    const int32_t* in = nullptr;
    const int32_t* b = nullptr;  // n*n operator matrix, centered Montgomery
    uint32_t limb = 0;
    uint32_t part = 0;
    uint32_t per_w = 0;  // b holds one n*n matrix per W point
    int accumulate = 0;  // 0: assign, +1: add, -1: subtract
};

constexpr int kMaxMatmulPlanes = 128;

// With w_src the planes read b as a CCMM view: W source map, X reversal and the part's i twist.
void launch_matmul(const GLArray<GLMatmulPlane, kMaxMatmulPlanes>& batch, int planes_in_launch,
                   const GLLimbTables* d_limbs, int row_count, int n, const uint32_t* w_src = nullptr);

struct GLPerWOperandSlot {
    int32_t* u = nullptr;
    int32_t* v = nullptr;
    uint32_t limb = 0;
    uint32_t fold_bits = 0;
    int32_t i_root_r2 = 0;
};
inline constexpr int kMaxPerWOperandSlots = 32;

void launch_per_w_block_operand(const float* tiles, const float* selectors, uint32_t blocks,
                                const GLArray<GLPerWOperandSlot, kMaxPerWOperandSlots>& slots, uint32_t slot_count,
                                const GLLimbTables* limbs, double multiplier, uint32_t n, uint32_t phi);

void launch_factored_operand(const float* left, const float* right, float* out, uint32_t n, uint32_t rank);

void launch_column_transforms(const void* u, const void* txt, const void* mw, void* stage, void* out, uint32_t count,
                              uint32_t n, uint32_t phi, uint32_t columns);
struct GLGatheredPlane {
    int32_t* out = nullptr;
    uint32_t limb = 0, fold_bits = 0, plaintext = 0;
};
inline constexpr int kWDotTerms = 64, kWDotLimbs = 20;
struct GLWDotPlanes {
    const int32_t* b[kWDotTerms][kWDotLimbs]{};
    const int32_t* a[kWDotTerms][kWDotLimbs]{};
    int32_t* out_b[kWDotLimbs]{};
    int32_t* out_a[kWDotLimbs]{};
    uint32_t limb[kWDotLimbs]{};
    const int32_t* pt = nullptr;
};
void launch_w_dot(const GLWDotPlanes& planes, int terms, int first, int limbs, const GLLimbTables* tables, uint32_t n,
                  bool accumulate);
inline constexpr int kMaxGatheredPlanes = 1024;
void launch_residues_x(const void* coefficients, const GLGatheredPlane* planes, size_t count, const GLLimbTables* limbs,
                       double multiplier, uint32_t n, uint32_t phi);

// count entries per slot from an FP32 or FP64 payload.
void launch_operand(const void* payload, bool fp32,
                    const GLArray<GLPerWOperandSlot, kMaxPerWOperandSlots>& slots, uint32_t slot_count,
                    const GLLimbTables* limbs, double multiplier, size_t count, uint32_t log_n);

}  // namespace cuda_gl
