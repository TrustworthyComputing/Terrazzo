#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <map>
#include <utility>
#include <vector>
#include <cuda_runtime_api.h>

#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "math/crt/gl_shadow_crt.hpp"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"

namespace cuda_gl {

struct GLRescaleDropTables {
    size_t position = 0;
    uint32_t limb = 0;
    uint64_t modulus = 0;
    int32_t q = 0;
    uint32_t q_inv = 0;
    std::unique_ptr<GLModUpDigitTables> bconv;
    std::vector<uint64_t> q_mod_dst;
};

struct GLRationalRescaleConstants {
    const GLRationalRescaleArgs* device = nullptr;
    GLRationalRescaleArgs upload{};
    std::vector<int32_t> m_mont, n_mont;
    std::vector<GLBConvExtra> extras;
    GLModUpDigitTables::Rows survivor_rows;
    GLModUpPlan survivor_plan{};
};

struct GLRationalRescaleCache {
    bool sealed = false;
    GLDeviceBuffer survivor_device;
    const std::array<std::unique_ptr<GLModUpDigitTables>, kGlMaxDrops + 1>* survivor_tables = nullptr;
    GLDeviceBuffer device;
    std::map<std::array<uint64_t, 3>, GLRationalRescaleConstants> entries;
};

struct GLLevelTables {
    std::vector<uint32_t> q_limbs, shadow_limbs;
    std::vector<GLRescaleDropTables> drop_tables;
    const GLModUpDst* fused_dst = nullptr;  // every Q limb, then the shadows
    std::vector<GLDeviceBuffer> device_tables;
};

// Modulus tables depend on the level and limb batches, not the Y extent.
struct GLKeyswitchTables : GLLevelTables {
    std::vector<std::unique_ptr<GLModUpDigitTables>> digit_tables;
    std::vector<std::vector<uint32_t>> digit_batch_dst;
    std::array<std::unique_ptr<GLModUpDigitTables>, kGlMaxDrops + 1> moddown_tables, survivor_tables;
    std::vector<uint64_t> p_mod_q;
    std::vector<int32_t> p_mont_q;
    // Modulo 2^sprout_bits: D/u_i of each upper digit and P^-1 P/p_i.
    std::vector<std::vector<uint64_t>> dhat_mod_sprout;
    std::vector<uint64_t> phat_mod_sprout;
};

// Context-owned setup; scratch pointers are bound per call.
struct GLKeyswitchData {
    const GLNTTTables& tables;
    GLKeyswitchGeometry geometry;
    size_t elems = 0, tile_extent = 0;
    size_t scratch_bytes = 0;
    bool big_output_accumulators = false;
    size_t sprout_bits = 0, shadow_count = 0;
    GLShadowCrtConsts fc{};
    uint64_t inv_u = 0, u = 0;  // U^-1 and U modulo 2^sprout_bits

    size_t limb_batches = 1;
    // Positions per limb batch = ceil(qp / limb batches); the last batch also holds the shadows.
    size_t batch_positions = 0, dig_stride = 0;
    bool galois_tiles = false;

    size_t acc_planes = 0;  // 4 * (qp + shadow_count)
    size_t src_planes = 0;  // 2 * (q count + shadow_count)
    size_t conv_base = 0;

    std::shared_ptr<GLKeyswitchTables> prepared;
    std::shared_ptr<GLRationalRescaleCache> rational_rescale_cache =
        std::make_shared<GLRationalRescaleCache>();

    GLKeyswitchData* galois = nullptr;
    const uint8_t* diagonals = nullptr;

    GLScratchStack* ws = nullptr;
};

class GLDeviceContext;
struct GLDeviceCiphertext;

}  // namespace cuda_gl
