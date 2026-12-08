#ifndef CUDA_GL_DEVICE_CONTEXT_IMPL_HPP
#define CUDA_GL_DEVICE_CONTEXT_IMPL_HPP

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "operations/core/gl_device_api.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "operations/keyswitch/gl_keyswitch_state.hpp"

namespace cuda_gl {

struct GLDeviceContext::SigmaLut {
    size_t line_count = 0;
    uint32_t* code[GLDevicePoly3D::kPartCount] = {nullptr, nullptr};
    GLDeviceBuffer code_owner[GLDevicePoly3D::kPartCount];
};

// A view keeps the main chain's primes through `output_level`, then the bootstrap's, then the skipped application
// primes.
struct GLChain {
    std::unique_ptr<GLNTTTables> tables;
    std::vector<uint64_t> q_moduli;
    std::vector<uint32_t> main_limbs;  // each Q position's main-chain limb; empty: the main chain
    size_t output_level = 0;
    size_t skipped = 0;
    std::map<std::tuple<size_t, size_t, size_t>, std::map<size_t, std::shared_ptr<GLKeyswitchTables>>>
        keyswitch_tables;
    std::map<std::tuple<size_t, size_t, size_t>, std::shared_ptr<GLRationalRescaleCache>> rational_rescale_caches;
    std::map<std::tuple<int, int64_t, size_t>, std::unique_ptr<GLKeyswitchKey>> op_keys;
    std::vector<std::unique_ptr<GLKeyswitchKey>> relin_keys;
    std::vector<std::unique_ptr<GLKeyswitchKey>> conj_transpose_keys;
    std::array<std::unique_ptr<GLKeyswitchKey>, 2> bootstrap_transpose_keys;
    std::map<std::pair<bool, size_t>, std::unique_ptr<GLKeyswitchData>> bootstrap_transpose_drivers;
    std::vector<std::unique_ptr<GLKeyswitchKey>> ctct_matmul_keys;
    std::map<size_t, std::shared_ptr<GLRescaleTables>> rescale_tables;
    std::map<std::tuple<int, int64_t, size_t, size_t>, std::unique_ptr<GLSproutKey>>
        sprout_keys;
    // Captured graphs are destroyed before the keys, tables and workspace they use.
    std::map<std::tuple<size_t, size_t, size_t, bool, bool>,
             std::unique_ptr<GLKeyswitchData>> keyswitch;
    std::shared_ptr<void> mod1_cache;
    std::shared_ptr<void> bootstrap_cache;
};

struct GLDeviceContext::Impl {
    bool preparing = true;
    size_t transient_budget = 0;
    std::map<std::pair<int, int64_t>, std::unique_ptr<SigmaLut>> sigma_luts;
    GLScratchStack scratch;
    GLDeviceBuffer graph_scratch;
    size_t graph_scratch_bytes = 0;
    std::unique_ptr<GLKeyswitchKey> dense_to_sparse_key;
    std::unique_ptr<GLWRotationKeys> w_rotation_keys;
    GLDeviceBuffer tau_w_src;
    GLDeviceBuffer galois_diagonals;
    GLChain main;
    // Destroyed before the main chain their keys view.
    std::map<size_t, std::unique_ptr<GLChain>> views;
    GLChain* chain = &main;
    std::map<size_t, std::unique_ptr<GLKeyswitchData>>
        dense_to_sparse_keyswitch_drivers;
};

GLKeyswitchGeometry gl_device_keyswitch_geometry(const GLDeviceContext& ctx, size_t level, bool full_p = false);
GLKeyswitchGeometry gl_device_w_bsgs_geometry(const GLDeviceContext& ctx, size_t level);

void gl_device_eval_y(GLDeviceContext& ctx, GLDeviceCiphertext& dst,
                      const GLDeviceCiphertext& src, bool inverse);

}  // namespace cuda_gl

#endif  // CUDA_GL_DEVICE_CONTEXT_IMPL_HPP
