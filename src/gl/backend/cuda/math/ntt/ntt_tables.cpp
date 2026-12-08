#include "runtime/gl_device_require.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/ntt/gl_ntt_cmem.cuh"
#include "math/ntt/gl_w127_tensor.hpp"
#include "gl/parameters/gl_device_parameter_generation.hpp"

#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "runtime/cuda_check.cuh"
#include "gl/context/gl_context.hpp"
#include "math/ntt.hpp"
#include "math/modarith.hpp"

namespace cuda_gl {
namespace {

int32_t* upload_mont_table(const uint32_t* src,
                           size_t count,
                           const GLHostMont& m,
                           std::vector<GLDeviceBuffer>& owned) {
    std::vector<int32_t> host(count);
    for (size_t i = 0; i < count; ++i) host[i] = gl_host_to_mont_centered(src[i], m);
    owned.push_back(gl_device_upload(host.data(), host.size() * sizeof(int32_t)));
    return static_cast<int32_t*>(owned.back().get());
}

const GLShoup* upload_shoup32_table(const MyVector<uint32_t>& words, const MyVector<uint32_t>& shoups,
                                    std::vector<GLDeviceBuffer>& owned) {
    std::vector<GLShoup> host(words.size());
    for (size_t i = 0; i < words.size(); ++i) host[i] = {words[i], shoups[i]};
    owned.push_back(gl_device_upload(host.data(), host.size() * sizeof(GLShoup)));
    return static_cast<const GLShoup*>(owned.back().get());
}

// The GPU applies the zero frequency through inv_p and -1/N itself.
GLRaderTables build_rader_tables(const GLRaderNTT& plan, std::vector<GLDeviceBuffer>& owned) {
    const GLCyclicNTT& conv = plan.convolution;
    gl_device_require<std::runtime_error>(conv.n == 256, "build_rader_tables: unexpected CPU Rader table size");
    GLRaderTables t;
    t.conv_fwd_shoup = upload_shoup32_table(conv.forward, conv.forward_shoup, owned);
    t.conv_inv_shoup = upload_shoup32_table(conv.inverse, conv.inverse_shoup, owned);
    t.khat_fwd_shoup = upload_shoup32_table(plan.forward_kernel, plan.forward_kernel_shoup, owned);
    t.khat_inv_shoup = upload_shoup32_table(plan.inverse_kernel, plan.inverse_kernel_shoup, owned);
    t.inv_p_shoup = {plan.inv_p, plan.inv_p_shoup};
    const uint32_t neg_inv_conv_len = conv.n_inv == 0 ? 0 : conv.q - conv.n_inv;
    t.neg_inv_conv_len_shoup = {neg_inv_conv_len, compute_shoup_u32(neg_inv_conv_len, conv.q)};
    return t;
}

GLXTables build_x_tables(const GLNTTPlan& plan, bool minus, const GLHostMont& m,
                         std::vector<GLDeviceBuffer>& owned) {
    const GLCyclicNTT& x = minus ? plan.x_minus : plan.x_plus;
    const size_t n = plan.n;
    gl_device_require<std::runtime_error>(x.n == n, "build_x_tables: unexpected CPU twiddle table size");
    MyVector<uint32_t> scaled(n);
    for (size_t i = 0; i < n; ++i) scaled[i] = mul_mod_shoup_u32(x.inverse[i], x.n_inv, x.n_inv_shoup, x.q);
    GLXTables t;
    t.fwd = upload_mont_table(x.forward.data(), n, m, owned);
    t.inv = upload_mont_table(x.inverse.data(), n, m, owned);
    t.inv_scaled = upload_mont_table(scaled.data(), n, m, owned);
    t.n_inv = gl_host_to_mont_centered(x.n_inv, m);
    t.final_psi = gl_host_to_mont_centered(x.inverse[1], m);
    t.final_psi_n_inv = gl_host_to_mont_centered(x.last_inverse, m);
    return t;
}

}  // namespace

GLHostMont gl_make_host_mont(uint64_t q) {
    GLHostMont m;
    m.q = q;
    m.r_mod = static_cast<uint64_t>((__uint128_t{1} << 32) % q);
    m.q_half = q >> 1;
    m.mu = ~uint64_t{0} / q;
    return m;
}

GLSModConst gl_make_smod_const(uint64_t q) {
    gl_device_require((q & 1ULL) != 0,
        "gl_make_smod_const: q must be odd");
    if (q >= (uint64_t{1} << 31)) {
        throw std::invalid_argument(
            "gl_make_smod_const: q must fit signed int32 (<2^31)");
    }
    GLSModConst c{};
    c.q = static_cast<int32_t>(q);
    uint32_t inv = 1;
    for (int i = 0; i < 5; ++i) {
        inv *= 2U - static_cast<uint32_t>(q) * inv;
    }
    c.q_inv = inv;
    const uint64_t r2 = static_cast<uint64_t>((__uint128_t{1} << 64) % q);
    const uint64_t one = static_cast<uint64_t>((__uint128_t{1} << 32) % q);
    const uint64_t half = q >> 1;
    c.r2 = static_cast<int32_t>(r2 > half ? r2 - q : r2);
    c.one_mont = static_cast<int32_t>(one > half ? one - q : one);
    c.mu = ~uint64_t{0} / q;
    return c;
}

GLNTTTables::GLNTTTables(
    size_t n,
    size_t p,
    const std::vector<uint64_t>& primes,
    const std::vector<const GLSplitModulusInfo*>& split_views,
    const std::vector<const GLNTTPlan*>& plan_views)
    : n_(n), p_(p), primes_(primes),
      split_views_(split_views), plan_views_(plan_views) {
    gl_device_require(!primes_.empty(),
        "GLNTTTables: empty prime list");
    gl_device_require(split_views_.size() == primes_.size() && plan_views_.size() == primes_.size(),
        "GLNTTTables: borrowed plan count mismatch");
    for (size_t i = 0; i < primes_.size(); ++i) {
        gl_device_require(split_views_[i] != nullptr && plan_views_[i] != nullptr &&
            split_views_[i]->modulus == primes_[i],
            "GLNTTTables: borrowed plan/modulus mismatch");
    }
    phi_ = plan_views_.front()->w_rader.phi;
    build_device_tables();
}

void GLNTTTables::build_device_tables() {
    host_mont_.reserve(primes_.size());
    host_limbs_.resize(primes_.size());

    for (size_t i = 0; i < primes_.size(); ++i) {
        const uint64_t q = primes_[i];
        gl_device_require(q > kGlDeviceTablePrimeLowExclusive && !(q > kGlDevicePrimeHighInclusive),
            "GLNTTTables: modulus outside the default table class");
        host_mont_.push_back(gl_make_host_mont(q));

        const GLHostMont& m = host_mont_.back();
        const GLNTTPlan& plan = *plan_views_[i];
        GLLimbTables& limb = host_limbs_[i];
        limb.smod = gl_make_smod_const(q);
        limb.i_root = i_roots(i)[0];
        limb.x_plus = build_x_tables(plan, false, m, owned_);
        limb.x_minus = build_x_tables(plan, true, m, owned_);
        const GLRaderNTT& rader = plan.w_rader;
        if (p_ == 127) {
            const uint64_t zeta = rader.zeta, inv = mod_inverse(zeta, q), inv127 = mod_inverse(127, q);
            for (const auto& [slot, root, scale] : {std::tuple{&limb.w127_fwd, zeta, uint64_t{1}},
                                                    std::tuple{&limb.w127_inv, inv, inv127}}) {
                // The blocks carry R = 2^32: the kernel reduces each accumulator sum once.
                std::vector<uint32_t> table =
                    gl_w127_table(uint32_t(q), uint32_t(root), uint32_t(scale * ((uint64_t{1} << 32) % q) % q));
                if (scale != 1) table[127 * 2] = uint32_t(gl_host_to_mont_centered(inv127, m));
                owned_.push_back(gl_device_upload(table.data(), table.size() * sizeof(uint32_t)));
                *slot = static_cast<const uint32_t*>(owned_.back().get());
            }
            continue;
        }
        limb.rader = build_rader_tables(rader, owned_);
        gl_device_require<std::runtime_error>(rader.phi == phi() &&
            rader.generator_powers.size() == phi() &&
            rader.inverse_generator_powers.size() == phi(),
            "GLNTTTables: unexpected Rader geometry");
        for (size_t j = 0; j < phi(); ++j)
            gl_device_require<std::runtime_error>(rader.generator_powers[j] == kGlNttCmem.gen_pow[j] &&
                rader.inverse_generator_powers[j] == kGlNttCmem.inv_gen_pow[j],
                "GLNTTTables: Rader tables require generator 3 modulo 257");
    }

    d_limbs_owner_ = gl_device_upload(host_limbs_.data(), host_limbs_.size() * sizeof(GLLimbTables));
    d_limbs_ = static_cast<GLLimbTables*>(d_limbs_owner_.get());
}

GLNTTTables::~GLNTTTables() = default;

std::array<int32_t, 2> GLNTTTables::i_roots(size_t limb) const {
    const int32_t root = gl_host_to_mont_centered(split_info(limb).i_root, host_mont(limb));
    return {root, -root};
}

}
