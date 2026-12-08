#ifndef CUDA_GL_NTT_TABLES_HPP
#define CUDA_GL_NTT_TABLES_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "math/modarith.hpp"

#include <cuda_runtime_api.h>

#include "math/modular/smod.cuh"
#include "math/ntt/gl_ntt_device_tables.hpp"
#include "runtime/gl_device_memory.hpp"

struct GLSplitModulusInfo;
struct GLNTTPlan;

namespace cuda_gl {

inline constexpr uint64_t kGlDeviceTablePrimeLowExclusive = uint64_t{1} << 20;

struct GLHostMont {
    uint64_t q = 0;
    uint64_t r_mod = 0;
    uint64_t q_half = 0;
    uint64_t mu = 0;  // floor(2^64 / q)
};

GLHostMont gl_make_host_mont(uint64_t q);
GLSModConst gl_make_smod_const(uint64_t q);
inline int32_t gl_host_centered(uint64_t canonical, uint64_t q) { return static_cast<int32_t>(center_mod_q(canonical, q)); }

inline int32_t gl_host_r_cubed_centered(uint64_t q) {
    const unsigned __int128 r = static_cast<unsigned __int128>(1) << 32;
    const uint64_t r1 = static_cast<uint64_t>(r % q);
    const uint64_t r2 = static_cast<uint64_t>(static_cast<unsigned __int128>(r1)*r1 % q);
    return gl_host_centered(static_cast<uint64_t>(static_cast<unsigned __int128>(r2)*r1 % q), q);
}

inline int32_t gl_host_to_mont_centered(uint64_t canonical, const GLHostMont& m) {
    const uint64_t t = barrett_reduce_u64(canonical * m.r_mod, m.q, m.mu);
    return static_cast<int32_t>(t > m.q_half ? t - m.q : t);
}

class GLNTTTables {
  public:
    GLNTTTables(size_t n,
                size_t p,
                const std::vector<uint64_t>& primes,
                const std::vector<const GLSplitModulusInfo*>& split_views,
                const std::vector<const GLNTTPlan*>& plan_views);
    ~GLNTTTables();

    GLNTTTables(const GLNTTTables&) = delete;
    GLNTTTables& operator=(const GLNTTTables&) = delete;

    size_t n() const { return n_; }
    size_t p() const { return p_; }
    size_t phi() const { return phi_; }
    size_t limb_count() const { return primes_.size(); }
    uint64_t modulus(size_t limb) const { return primes_[limb]; }
    const GLNTTPlan& host_plan(size_t limb) const { return *plan_views_[limb]; }
    const GLSplitModulusInfo& split_info(size_t limb) const { return *split_views_[limb]; }
    const GLHostMont& host_mont(size_t limb) const { return host_mont_[limb]; }
    const GLSModConst& smod(size_t limb) const { return host_limbs_[limb].smod; }
    std::array<int32_t, 2> i_roots(size_t limb) const;

    const GLLimbTables& limb(size_t limb) const { return host_limbs_[limb]; }
    const GLLimbTables* device_limb_tables() const { return d_limbs_; }

  private:
    void build_device_tables();

    size_t n_ = 0, p_ = 0, phi_ = 0;
    std::vector<uint64_t> primes_;
    std::vector<const GLSplitModulusInfo*> split_views_;
    std::vector<const GLNTTPlan*> plan_views_;
    std::vector<GLHostMont> host_mont_;
    std::vector<GLLimbTables> host_limbs_;
    GLDeviceBuffer d_limbs_owner_;
    std::vector<GLDeviceBuffer> owned_;
    GLLimbTables* d_limbs_ = nullptr;
};

}

#endif
