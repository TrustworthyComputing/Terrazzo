#include "runtime/gl_device_require.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "gl/context/gl_context.hpp"

#include "runtime/cuda_check.cuh"
#include "math/modarith.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"

namespace cuda_gl {

GLModUpDigitTables::GLModUpDigitTables(const GLNTTTables& tables,
                                       const std::vector<uint32_t>& src_limbs,
                                       const std::vector<uint32_t>& dst_limbs,
                                       size_t bottom_sprout_bits,
                                       std::vector<GLBConvExtra> extras) {
    const size_t alpha = src_limbs.size(), k_out = dst_limbs.size();
    gl_device_require(alpha != 0 && k_out != 0 && alpha <= kGlKsMaxSrc && k_out <= 128 && bottom_sprout_bits <= 31,
        "GLModUpDigitTables: alpha must be 1 to 32, k_out 1 to 128 and the bottom sprout at most 31 bits");
    for (uint32_t l : src_limbs) {
        gl_device_require(l < tables.limb_count() && std::find(dst_limbs.begin(), dst_limbs.end(), l) == dst_limbs.end(),
            "GLModUpDigitTables: a source limb is out of range or also a target");
        src_moduli_.push_back(tables.modulus(l));
    }
    for (uint32_t l : dst_limbs) {
        gl_device_require(l < tables.limb_count(), "GLModUpDigitTables: target limb out of range");
        dst_moduli_.push_back(tables.modulus(l));
    }
    tables_ = &tables;
    dst_limbs_ = dst_limbs;
    // Approximate-CRT constants of the source basis E Q (E = 2^bottom_sprout_bits for the grafted bottom digit, else
    // 1).
    const auto product_mod = [&](uint64_t m, size_t skip) {
        uint64_t product = 1;
        for (size_t k = 0; k < alpha; ++k)
            if (k != skip) product = gl_host_bconv_mul_mod(product, src_moduli_[k], m);
        return product;
    };
    const auto hat_mod = [&](uint64_t m, size_t i) {
        return gl_host_bconv_mul_mod((uint64_t{1} << bottom_sprout_bits) % m, product_mod(m, i), m);
    };
    std::vector<GLModUpDst> h_dst(k_out);
    qhat_r_.resize(k_out * alpha);
    for (size_t j = 0; j < k_out; ++j) {
        h_dst[j] = gl_host_make_modup_dst(tables, dst_limbs[j]);
        for (size_t i = 0; i < alpha; ++i)
            qhat_r_[j * alpha + i] = gl_host_bconv_r_factor(hat_mod(dst_moduli_[j], i), tables.host_mont(dst_limbs[j]));
        source_product_mod_dst_.push_back(product_mod(dst_moduli_[j], alpha));
    }
    std::vector<GLBConvSrc> h_bconv_src(alpha);
    for (size_t i = 0; i < alpha; ++i) {
        const uint64_t q = src_moduli_[i], qhat_inv = mod_inverse(hat_mod(q, i), q);
        const GLSplitModulusInfo& split = tables.split_info(src_limbs[i]);
        const auto factor = [&](uint64_t x) { return gl_host_centered(gl_host_bconv_mul_mod(x, qhat_inv, q), q); };
        h_bconv_src[i] = {tables.smod(src_limbs[i]).q, tables.smod(src_limbs[i]).q_inv, factor(split.inv_two),
                          factor(split.inv_two_i)};
    }
    if (bottom_sprout_bits)
        extras.insert(extras.begin(), {source_product_mod_dst_, uint64_t{1} << (bottom_sprout_bits - 1)});
    const size_t extra = extras.size();
    std::vector<std::vector<uint64_t>> extra_weights;
    for (const auto& row : extras) {
        gl_device_require((row.weights.empty() || row.weights.size() == k_out) && alpha + extra <= kGlKsMaxSrc,
            "GLModUpDigitTables: invalid extra rows");
        extra_bounds_.push_back(row.bound);
        extra_weights.push_back(row.weights);
    }
    const Rows rows = certify(extra_weights);
    auto upload = [this](const auto& host) {
        owned_.push_back(gl_device_upload(host.data(), host.size() * sizeof(host[0])));
        return static_cast<const std::remove_cvref_t<decltype(host[0])>*>(owned_.back().get());
    };
    plan_.dst = upload(h_dst);
    plan_.qhat_r = upload(qhat_r_);
    if (rows.certified) plan_.qhat_rc = upload(rows.qhat_rc);
    if (extra && std::all_of(extras.begin(), extras.end(), [](const auto& row) { return !row.weights.empty(); }))
        plan_.extra_w = upload(rows.extra_w);
    plan_.extra = static_cast<int>(extra);
    plan_.bconv_src = upload(h_bconv_src);
    plan_.bconv_dst = upload(rows.dst);
    plan_.alpha = static_cast<int>(alpha);
    plan_.k_out = static_cast<int>(k_out);
}

// Certified rows c qhat_r R for the least c <= 4096 whose row bound fits int64 (factor c^-1); else chunked rows w R.
GLModUpDigitTables::Rows GLModUpDigitTables::certify(std::vector<std::vector<uint64_t>> extra_weights) const {
    const size_t alpha = src_moduli_.size(), k_out = dst_moduli_.size(), extra = extra_bounds_.size();
    gl_device_require(extra_weights.size() <= extra, "GLModUpDigitTables: too many extra rows");
    extra_weights.resize(extra);
    using U128 = unsigned __int128;
    constexpr U128 limit = static_cast<U128>(std::numeric_limits<int64_t>::max());
    const auto magnitude = [](int32_t v) { return static_cast<uint64_t>(v < 0 ? -int64_t{v} : v); };
    Rows rows;
    rows.qhat_rc.resize(k_out * alpha);
    rows.extra_w.resize(k_out * extra);
    std::vector<int32_t> extra_r(k_out * extra), extra_c(k_out * extra);
    std::vector<uint64_t> h_c(k_out, 1);
    // Every row's uncertified weights; a row without weights contributes (p >> 1) R^-1 in both forms.
    for (size_t j = 0; j < k_out; ++j) {
        const uint64_t p = dst_moduli_[j];
        const GLHostMont& mont = tables_->host_mont(dst_limbs_[j]);
        for (size_t e = 0; e < extra; ++e)
            extra_r[j * extra + e] = extra_weights[e].empty()
                ? gl_host_centered(gl_host_bconv_mul_mod(p >> 1, mod_inverse(mont.r_mod % p, p), p), p)
                : gl_host_bconv_r_factor(extra_weights[e].at(j), mont);
    }
    bool certified = true;
    for (size_t j = 0; certified && j < k_out; ++j) {
        const uint64_t p = dst_moduli_[j];
        const GLHostMont& mont = tables_->host_mont(dst_limbs_[j]);
        const auto scaled = [&](int32_t w, uint64_t c) {
            const uint64_t w_r = gl_host_bconv_mul_mod(static_cast<uint64_t>(w < 0 ? w + int64_t(p) : w), mont.r_mod, p);
            return gl_host_centered(gl_host_bconv_mul_mod(c, w_r, p), p);
        };
        uint64_t c = 1;
        for (; c <= 4096; ++c) {
            U128 bound = 0;
            for (size_t i = 0; i < alpha; ++i) {
                rows.qhat_rc[j * alpha + i] = scaled(qhat_r_[j * alpha + i], c);
                bound += static_cast<U128>(src_moduli_[i] >> 1) * magnitude(rows.qhat_rc[j * alpha + i]);
            }
            for (size_t e = 0; e < extra; ++e) {
                extra_c[j * extra + e] = extra_weights[e].empty() ? gl_host_centered(gl_host_bconv_mul_mod(c, p >> 1, p), p)
                    : scaled(extra_r[j * extra + e], c);
                bound += static_cast<U128>(extra_bounds_[e]) * magnitude(extra_c[j * extra + e]);
            }
            if (bound <= limit) break;
        }
        certified = c <= 4096;
        h_c[j] = c;
    }
    rows.certified = certified;
    rows.extra_w = certified ? extra_c : extra_r;
    rows.dst.resize(k_out);
    for (size_t j = 0; j < k_out; ++j) {
        const uint64_t p = dst_moduli_[j];
        const GLHostMont& mont = tables_->host_mont(dst_limbs_[j]);
        const uint64_t i_root = tables_->split_info(dst_limbs_[j]).i_root;
        // Montgomery forms: factor x is stored as x R.
        const uint64_t factor = certified ? mod_inverse(h_c[j] % p, p) : mont.r_mod;
        const uint64_t f = gl_host_bconv_mul_mod(factor, mont.r_mod, p);
        rows.dst[j] = {static_cast<int32_t>(p), tables_->smod(dst_limbs_[j]).q_inv, 1.0f / static_cast<float>(p),
                       certified && h_c[j] == 1 ? 0 : gl_host_centered(f, p),
                       gl_host_centered(gl_host_bconv_mul_mod(f, i_root, p), p)};
    }
    return rows;
}

GLModUpDigitTables::~GLModUpDigitTables() = default;

}  // namespace cuda_gl
