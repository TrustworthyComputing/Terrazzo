#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>
#include <cuda_runtime_api.h>
#include <optional>
#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string>

#include "runtime/cuda_check.cuh"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "runtime/gl_device_plane_ops.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "gl/context/gl_key_seed.hpp"
#include "gl/context/gl_context.hpp"
#include "operations/keyswitch/gl_keyswitch_state.hpp"
#include "runtime/gl_device_ciphertext.hpp"
#include "math/modarith.hpp"
#include "math/modular/smod.cuh"
#include "operations/core/gl_device_api.hpp"
#include "runtime/gl_device_batch.cuh"
#include "math/elementwise/gl_elementwise.hpp"

namespace cuda_gl {

inline uint64_t gl_inverse_mod_sprout(const GLNTTTables& tables, const std::vector<uint32_t>& limbs,
                                      size_t sprout_bits) {
    uint64_t product = 1;
    for (uint32_t limb : limbs) product *= tables.modulus(limb);
    return inverse_mod_pow2(product, sprout_bits);
}

namespace {

void append_transform_pair(std::vector<GLPlaneRef>& planes, const GLMutablePlanePairs& pairs, size_t index,
                           uint32_t limb) {
    planes.push_back({pairs.u[index], limb, 0});
    planes.push_back({pairs.v[index], limb, 1});
}

std::vector<GLPlaneRef> ks_planes(const GLMutablePlanePairs& pairs, const std::vector<uint32_t>& limbs) {
    std::vector<GLPlaneRef> planes;
    for (size_t i = 0; i < limbs.size(); ++i) append_transform_pair(planes, pairs, i, limbs[i]);
    return planes;
}

void launch_axis(bool w_axis, GLNTTDirection dir, const std::vector<GLPlaneRef>& planes, const GLNTTTables& tables,
                 cudaStream_t stream, size_t tile_extent) {
    gl_device_ntt({.planes = planes, .dir = dir, .stream = stream}, tables, w_axis ? GLAxis::W : GLAxis::X,
                  tile_extent);
}

void launch_domain(const std::vector<GLPlaneRef>& planes, GLDomain from, GLDomain to,
                   const GLNTTTables& tables, cudaStream_t stream, size_t tile_extent) {
    for (const GLDomain d : {from, to})
        gl_device_require(d == GLDomain::Coeff || d == GLDomain::EvalW || d == GLDomain::EvalXW,
            "keyswitch planes: unsupported domain");
    if (planes.empty()) return;
    const bool x_from = from == GLDomain::EvalXW, x_to = to == GLDomain::EvalXW;
    const bool w_from = from != GLDomain::Coeff, w_to = to != GLDomain::Coeff;
    if (x_from && !x_to) launch_axis(false, GLNTTDirection::kInverse, planes, tables, stream, tile_extent);
    if (w_from != w_to)
        launch_axis(true, w_to ? GLNTTDirection::kForward : GLNTTDirection::kInverse, planes, tables, stream, tile_extent);
    if (!x_from && x_to) launch_axis(false, GLNTTDirection::kForward, planes, tables, stream, tile_extent);
}

void launch_forward_xw(const std::vector<GLPlaneRef>& planes, const GLNTTTables& tables,
                       cudaStream_t stream, size_t tile_extent) {
    launch_axis(false, GLNTTDirection::kForward, planes, tables, stream, tile_extent);
    launch_axis(true, GLNTTDirection::kForward, planes, tables, stream, tile_extent);
}

void launch_inverse_wx(const std::vector<GLPlaneRef>& planes, const GLNTTTables& tables, cudaStream_t stream,
                       size_t tile_extent) {
    launch_axis(true, GLNTTDirection::kInverse, planes, tables, stream, tile_extent);
    launch_axis(false, GLNTTDirection::kInverse, planes, tables, stream, tile_extent);
}

void append_accumulator_transforms(std::vector<GLPlaneRef>& planes, std::span<const GLModDownComponent> operands,
                                   const std::vector<uint32_t>& source_limbs, size_t offset = 0) {
    for (size_t i = 0; i < source_limbs.size(); ++i)
        for (const auto& component : operands)
            append_transform_pair(planes, component.accumulator, offset + i, source_limbs[i]);
}

}  // namespace

inline void validate_keyswitch_geometry(
    const GLNTTTables& tables, const GLKeyswitchGeometry& geometry,
    size_t shadow_count = 0) {
    if (!geometry.q_count() || !geometry.p_count() ||
        geometry.p_count() > kGlKsMaxSrc ||
        geometry.qp_count() + shadow_count > kGlKsMaxQp ||
        geometry.digit_count() > kGlKsMaxDigits)
        throw std::invalid_argument("keyswitch: invalid Q/P/digit counts");
    for (size_t pos = 0; pos < geometry.qp_count(); ++pos)
        if (geometry.table_limb(pos) >= tables.limb_count())
            throw std::invalid_argument("keyswitch: table limb out of range");
    std::vector<bool> seen(geometry.q_count());
    for (const auto& digit : geometry.digits) {
        if (digit.empty() || digit.size() > kGlKsMaxSrc)
            throw std::invalid_argument("keyswitch: digit width out of range");
        for (uint32_t pos : digit) {
            if (pos >= seen.size() || seen[pos])
                throw std::invalid_argument("keyswitch: digits must partition Q");
            seen[pos] = true;
        }
    }
    if (!geometry.digits.empty() && std::find(seen.begin(), seen.end(), false) != seen.end())
        throw std::invalid_argument("keyswitch: digits must cover every Q position");
}

inline std::vector<uint32_t> keyswitch_digit_sources(
    const GLKeyswitchGeometry& geometry, size_t digit) {
    std::vector<uint32_t> limbs;
    for (uint32_t position : geometry.digits[digit])
        limbs.push_back(geometry.q_limbs[position]);
    return limbs;
}

inline uint32_t own_digit_bit(const GLKeyswitchGeometry& geometry, size_t z) {
    for (size_t d = 0; d < geometry.digit_count(); ++d) {
        const auto& digit = geometry.digits[d];
        if (std::find(digit.begin(), digit.end(), z) != digit.end()) return 1u << d;
    }
    return 0;
}

inline std::vector<uint32_t> keyswitch_digit_destinations(
    const GLKeyswitchGeometry& geometry, size_t digit, size_t begin, size_t end,
    std::vector<uint32_t>* positions = nullptr) {
    const auto& sources = geometry.digits[digit];
    std::vector<uint32_t> limbs;
    for (size_t position = begin; position < end; ++position) {
        if (std::find(sources.begin(), sources.end(), position) != sources.end())
            continue;
        limbs.push_back(geometry.table_limb(position));
        if (positions) positions->push_back(static_cast<uint32_t>(position));
    }
    return limbs;
}

inline void validate_moddown_operands(
    std::span<const GLModDownComponent> operands,
    size_t q_count,
    size_t qp_count,
    const char* operation) {
    for (const auto& component : operands) {
        const auto valid = [](const GLMutablePlanePairs& pair,
                              size_t count) {
            return pair.paired() && pair.size() >= count;
        };
        if (!valid(component.accumulator, qp_count) ||
            !valid(component.correction, q_count) ||
            !valid(component.output, q_count)) {
            throw std::invalid_argument(std::string(operation) +
                                        ": short or unpaired plane bundle");
        }
    }
}

inline GLBConvPtrs prepare_bconv_stage(
    const GLMutablePlanePairs& source, size_t offset, size_t count,
    const GLMutablePlanePairs& output) {
    GLBConvPtrs args{};
    std::copy_n(source.u.begin() + offset, count, args.src_u);
    std::copy_n(source.v.begin() + offset, count, args.src_v);
    std::copy(output.u.begin(), output.u.end(), args.dst_u);
    std::copy(output.v.begin(), output.v.end(), args.dst_v);
    return args;
}

inline void append_moddown_epilogue(
    std::vector<GLPlaneRef>& planes, std::vector<GLModDownEpilogue>& finishes,
    uint32_t limb, std::array<int32_t*, 2> correction,
    std::array<int32_t*, 2> output = {}, int32_t m_mont = 0, int32_t n_mont = 0) {
    for (uint32_t part = 0; part < 2; ++part) {
        planes.push_back({correction[part], limb, part});
        finishes.push_back({nullptr, output[part], m_mont, n_mont});
    }
}

inline void push_p_direct(std::vector<GLLinearPlane>& planes, std::array<int32_t*, 2> acc,
                        std::array<const int32_t*, 2> out, int32_t p_mont, const GLSModConst& c) {
    for (size_t part = 0; part < 2; ++part) planes.push_back(gl_linear_plane(acc[part], out[part], p_mont, c, true));
}

struct GLKeyswitchSources {
    std::vector<GLPlaneRef> planes;
    std::vector<GLWProductSource> products;

    void add(int32_t* su, int32_t* sv, uint32_t limb, const int32_t* in_u, const int32_t* in_v) {
        planes.push_back({su, limb, 0, in_u});
        planes.push_back({sv, limb, 1, in_v});
    }
    void add(int32_t* su, int32_t* sv, uint32_t limb, const GLKeyswitchProduct& product,
             size_t position, int32_t factor_mont) {
        planes.push_back({su, limb, 0});
        planes.push_back({sv, limb, 1});
        products.push_back({product.lhs[1].u[position], product.rhs[1].u[position], factor_mont});
        products.push_back({product.lhs[1].v[position], product.rhs[1].v[position], factor_mont});
    }
    void to_coeff(const GLNTTTables& tables, size_t extent, bool eval_w, cudaStream_t stream,
                  uint32_t rhs_y_mask = ~uint32_t{0}) {
        if (products.empty()) gl_device_ntt_w({.planes = planes, .dir = GLNTTDirection::kInverse, .stream = stream}, tables,
                                              extent);
        else gl_device_ntt_w({.planes = planes, .dir = GLNTTDirection::kInverse, .stream = stream}, tables, extent,
                             products, rhs_y_mask);
        for (auto& plane : planes) plane.input = nullptr;
        if (!eval_w) launch_axis(false, GLNTTDirection::kInverse, planes, tables, stream, extent);
    }
};

template <class Key, class Source>
std::array<GLKeyMultTarget, 2> make_keymult_args(
    const Key& key, size_t position, uint32_t limb, size_t digit_count,
    Source source, std::array<int32_t*, 2> b, std::array<int32_t*, 2> a) {
    std::array<GLKeyMultTarget, 2> targets{};
    for (size_t part = 0; part < 2; ++part) {
        auto& target = targets[part];
        for (size_t d = 0; d < digit_count; ++d) {
            target.digits[d].plane = source(d)[part];
            target.digits[d].key_b = key.plane(d, position, 0, part);
            target.digits[d].key_a = key.plane(d, position, 1, part);
        }
        target.out_b = b[part];
        target.out_a = a[part];
        target.limb = limb;
    }
    return targets;
}

inline std::array<GLKeyMultTarget, 2> keymult_limb_targets(
    std::array<GLKeyMultTarget, 2> targets, uint32_t own, const GLKeyswitchProduct* product = nullptr,
    size_t position = 0, int32_t factor_mont = 0) {
    for (size_t part = 0; product && part < 2; ++part)
        for (size_t d = 0; d < kGlKsMaxDigits; ++d) {
            if (((own >> d) & 1u) == 0) continue;
            GLKeyMultDigit& digit = targets[part].digits[d];
            digit.plane = nullptr;
            digit.product_lhs = part == 0 ? product->lhs[1].u[position] : product->lhs[1].v[position];
            digit.product_rhs = part == 0 ? product->rhs[1].u[position] : product->rhs[1].v[position];
            digit.product_factor_mont = factor_mont;
        }
    return targets;
}

inline void bind_direct_product(GLKeyMultTarget& target,
    const GLKeyswitchProduct& product, size_t position, size_t part,
    int32_t factor_mont) {
    const auto plane = [=](const auto& pairs) {
        return part == 0 ? pairs.u[position] : pairs.v[position];
    };
    target.direct.l0 = plane(product.lhs[0]);
    target.direct.l1 = plane(product.lhs[1]);
    target.direct.r0 = plane(product.rhs[0]);
    target.direct.r1 = plane(product.rhs[1]);
    if (!product.correction[0].u.empty()) {
        target.direct.c0 = plane(product.correction[0]);
        target.direct.c1 = plane(product.correction[1]);
        target.direct.correction_mont = product.correction_mont[position];
    }
    target.direct.factor_mont = factor_mont;
    target.direct.constant_mont = product.constant_mont.empty() ? 0 : product.constant_mont[position];
    target.direct.square = product.square ? 1u : 0u;
}

inline void bind_direct_term(GLKeyMultTarget& target, size_t part,
    const GLKeyswitchProduct* product, size_t position, int32_t factor_mont,
    const int32_t* b, const int32_t* a, int32_t p_mont) {
    if (product) {
        bind_direct_product(target, *product, position, part, factor_mont);
    } else {
        target.direct.l0 = b;
        target.direct.l1 = a;
    }
    target.direct.p_mont = p_mont;
}

inline GLKeySeedArgs keyswitch_seed_args(const GLKeyswitchKey& key) {
    GLKeySeedArgs args{};
    if (key.seeded()) std::copy_n(key.seed().w, 8, args.seed);
    return args;
}

inline const GLRationalRescaleConstants& rational_rescale_constants(
    GLRationalRescaleCache& cache,
    const GLNTTTables& tables, const std::vector<uint32_t>& units,
    const std::vector<GLRescaleDropTables>& drops, size_t sprout_bits,
    size_t k, size_t c, size_t b = 0,
    const std::vector<uint64_t>* p_mod_q = nullptr) {
    if (k > drops.size() || k >= units.size() ||
        sprout_bits > 31 || c > 31 - sprout_bits || b > sprout_bits + c)
        throw std::invalid_argument("invalid rational rescale constants");
    const std::array<uint64_t, 3> key{k, c, b};
    const size_t surv = units.size() - k;
    const bool tail = p_mod_q && cache.survivor_tables && (sprout_bits || c) && k;
    const auto survivor_plan = [&](GLRationalRescaleConstants& entry) -> GLRationalRescaleConstants& {
        if (tail && entry.survivor_plan.qhat_r == nullptr) {
            if (cache.sealed) throw std::runtime_error("cuda_gl: the survivor BConv plan is not resident");
            std::vector<std::vector<uint64_t>> canonical;
            for (const auto& row : entry.extras) canonical.push_back(row.weights);
            const GLModUpDigitTables& base = *(*cache.survivor_tables)[k];
            entry.survivor_rows = base.certify(canonical);
            entry.survivor_plan = base.device_plan();
        }
        return entry;
    };
    if (const auto found = cache.entries.find(key); found != cache.entries.end())
        return survivor_plan(found->second);
    if (cache.sealed)
        throw std::runtime_error("cuda_gl: rescale constants are not resident (Q=" +
            std::to_string(units.size()) + ", sprout_bits=" + std::to_string(sprout_bits) +
            ", drops=" + std::to_string(k) + ", grow=" + std::to_string(c) +
            ", shrink=" + std::to_string(b) + ")");
    GLRationalRescaleConstants out;
    out.m_mont.resize(surv);
    out.n_mont.resize(surv);
    out.extras.resize(k + (b != 0), {std::vector<uint64_t>(surv), 0});
    for (size_t d = 0; d < k; ++d) out.extras[d].bound = drops[d].modulus >> 1;
    if (b) out.extras[k].bound = uint64_t{1} << (b - 1);
    for (size_t j = 0; j < surv; ++j) {
        const uint32_t limb = units[j];
        const uint64_t q = tables.modulus(limb);
        const auto& mont = tables.host_mont(limb);
        uint64_t inv_drops = 1;
        for (size_t d = 0; d < k; ++d)
            inv_drops = inv_drops * mod_inverse(drops[d].q_mod_dst[j], q) % q;
        const uint64_t nval = inv_drops * ((uint64_t{1} << c) % q) % q;
        uint64_t mval = nval;
        if (p_mod_q) mval = mval * mod_inverse((*p_mod_q)[j], q) % q;
        if (b) mval = mval * mod_inverse((uint64_t{1} << b) % q, q) % q;
        out.m_mont[j] = gl_host_to_mont_centered(mval, mont);
        out.n_mont[j] = gl_host_to_mont_centered(nval, mont);
        if (b || !p_mod_q) {
            uint64_t v = p_mod_q ? (*p_mod_q)[j] % q : 1;
            v = v * mod_inverse((uint64_t{1} << c) % q, q) % q;
            for (size_t d = 0; d < k; ++d) v = v * drops[d].q_mod_dst[j] % q;
            out.upload.shift_coef_mont[j] = gl_host_to_mont_centered(v, mont);
            if (b) out.extras[k].weights[j] = v;
        }
    }
    for (size_t d = 0; d < k; ++d) {
        for (size_t j = 0; j < drops[d].position; ++j) {
            const uint32_t limb = units[j];
            const uint64_t q = tables.modulus(limb);
            const auto& mont = tables.host_mont(limb);
            if (j < surv) {
                uint64_t v = p_mod_q ? (*p_mod_q)[j] % q : 1;
                v = v * mod_inverse((uint64_t{1} << c) % q, q) % q;
                for (size_t e = 0; e < d; ++e) v = v * drops[e].q_mod_dst[j] % q;
                out.upload.coef[d][j] = gl_host_to_mont_centered(v, mont);
                out.extras[d].weights[j] = v;
            } else {
                out.upload.chain_mont[d][j - surv] = gl_host_to_mont_centered(
                    mod_inverse(drops[d].q_mod_dst[j], q), mont);
            }
        }
        // Reduction mod 2^a uses the low a bits of this inverse; one 31-bit inverse covers every sprout width.
        constexpr uint64_t mask = (uint64_t{1} << 31) - 1;
        const uint64_t q2a = drops[d].modulus & mask;
        uint64_t inv = q2a;
        for (int it = 0; it < 6; ++it) inv *= 2 - q2a * inv;
        out.upload.inv_q_mod_sprout[d] = inv & mask;
        const uint64_t q = drops[d].modulus;
        uint64_t adjusted = (uint64_t{1} << c) % q;
        if (p_mod_q) adjusted = gl_host_bconv_mul_mod(
            adjusted, mod_inverse((*p_mod_q)[drops[d].position], q), q);
        const auto& split = tables.split_info(drops[d].limb);
        out.upload.drop_correction_factor[d] = gl_host_centered(adjusted, q);
        out.upload.drop_re_factor[d] = gl_host_centered(
            gl_host_bconv_mul_mod(split.inv_two, adjusted, q), q);
        out.upload.drop_im_factor[d] = gl_host_centered(
            gl_host_bconv_mul_mod(split.inv_two_i, adjusted, q), q);
    }
    return survivor_plan(cache.entries.emplace(key, std::move(out)).first->second);
}

inline void seal_rational_rescale_constants(GLRationalRescaleCache& cache) {
    if (cache.sealed) return;
    std::vector<GLRationalRescaleArgs> host;
    host.reserve(cache.entries.size());
    for (const auto& [key, constants] : cache.entries) host.push_back(constants.upload);
    if (!host.empty()) {
        cache.device = gl_device_upload(host.data(), host.size() * sizeof(host.front()));
        auto* device = static_cast<GLRationalRescaleArgs*>(cache.device.get());
        size_t i = 0;
        for (auto& [key, constants] : cache.entries) constants.device = device + i++;
    }
    std::vector<int32_t> rows;
    const auto append = [&](const auto& v) {
        const size_t words = v.size() * sizeof(v.front()) / sizeof(int32_t), at = rows.size();
        rows.resize(at + ((words + 3) & ~size_t{3}));
        std::memcpy(rows.data() + at, v.data(), v.size() * sizeof(v.front()));
        return at;
    };
    std::vector<std::array<size_t, 3>> offsets;
    for (auto& [key, constants] : cache.entries) {
        const auto& r = constants.survivor_rows;
        if (r.dst.empty()) continue;
        offsets.push_back({r.certified ? append(r.qhat_rc) : size_t(-1), append(r.extra_w), append(r.dst)});
    }
    if (!rows.empty()) {
        cache.survivor_device = gl_device_upload(rows.data(), rows.size() * sizeof(int32_t));
        const auto* device = static_cast<const int32_t*>(cache.survivor_device.get());
        size_t i = 0;
        for (auto& [key, constants] : cache.entries) {
            if (constants.survivor_rows.dst.empty()) continue;
            const auto& at = offsets[i++];
            auto& plan = constants.survivor_plan;
            plan.qhat_rc = at[0] == size_t(-1) ? nullptr : device + at[0];
            plan.extra_w = device + at[1];
            plan.bconv_dst = reinterpret_cast<const GLBConvDst*>(device + at[2]);
            constants.survivor_rows = {};
        }
    }
    cache.sealed = true;
}

inline int32_t scale_rational_rescale_constant(int32_t value, uint64_t a, uint64_t b, uint64_t q) {
    if (a == 1 && b == 1) return value;
    const uint64_t residue = value < 0 ? uint64_t(int64_t(value) + int64_t(q)) : uint64_t(value);
    const uint64_t factor = static_cast<unsigned __int128>(a % q) * (b % q) % q;
    return gl_host_centered(static_cast<unsigned __int128>(residue) * factor % q, q);
}

inline GLSproutModDownArgs sprout_moddown_args(
    const GLLevelTables& level, const GLRationalRescaleConstants& constants, size_t sprout_bits,
    size_t k, size_t grow, size_t shrink, std::array<const GLMutablePlanePairs*, 2> drops,
    std::array<const GLMutablePlanePairs*, 2> folded, size_t folded_offset,
    std::array<const GLMutablePlanePairs*, 2> corrections,
    std::array<const GLKeyswitchComponent*, 2> outputs) {
    const size_t qc = level.q_limbs.size(), sc = level.shadow_limbs.size(), surv = qc - k;
    GLSproutModDownArgs ra{};
    ra.constants = constants.device;
    ra.survivor_count = static_cast<int>(surv);
    ra.shadow_output_count = static_cast<int>(sc);
    ra.drop_count = static_cast<int>(k);
    ra.grow_bits = static_cast<int>(grow);
    ra.shrink_bits = static_cast<int>(shrink);
    ra.shadow_dst = level.fused_dst + qc;
    ra.mask_new = (uint64_t{1} << (sprout_bits + grow)) - 1;
    for (size_t d = 0; d < k; ++d) {
        const GLRescaleDropTables& dt = level.drop_tables[d];
        ra.d_re_factor[d] = constants.upload.drop_re_factor[d];
        ra.d_im_factor[d] = constants.upload.drop_im_factor[d];
        ra.d_q[d] = dt.q;
        ra.d_q_inv[d] = dt.q_inv;
        ra.drop_pos[d] = static_cast<int>(dt.position);
    }
    for (size_t comp = 0; comp < 2; ++comp) {
        if (outputs[comp] == nullptr) { ra.component_count = comp; break; }
        for (size_t d = 0; d < k; ++d) {
            ra.drop_u[comp][d] = drops[comp]->u[level.drop_tables[d].position];
            ra.drop_v[comp][d] = drops[comp]->v[level.drop_tables[d].position];
        }
        for (size_t j = 0; j < outputs[comp]->shadows.size(); ++j) {
            if (folded[comp]) {
                ra.acc_sh_u[comp][j] = folded[comp]->u[folded_offset + j];
                ra.acc_sh_v[comp][j] = folded[comp]->v[folded_offset + j];
            }
            ra.shadow_u[comp][j] = outputs[comp]->shadows.u[j];
            ra.shadow_v[comp][j] = outputs[comp]->shadows.v[j];
        }
        for (size_t j = 0; j < surv; ++j) {
            ra.corr_u[comp][j] = corrections[comp]->u[j];
            ra.corr_v[comp][j] = corrections[comp]->v[j];
        }
    }
    return ra;
}

inline void validate_rescale_extent(const GLDeviceContext& ctx, size_t extent) {
    if (!extent || extent > ctx.n() || ctx.n() % extent || (extent & (extent - 1)))
        throw std::invalid_argument("rescale: Y extent must be a power of two at most n and divide n");
}

struct GLRescaleTables : GLLevelTables {
    std::array<std::vector<int32_t>, 32> inverse_pow2;
    GLShadowCrtConsts shadow_crt{};
    std::shared_ptr<GLRationalRescaleCache> rational_rescale_cache =
        std::make_shared<GLRationalRescaleCache>();
};

inline void initialize_rescale_tables(
    const GLNTTTables& tables, const std::vector<uint32_t>& units,
    const std::vector<uint32_t>& shadows, std::vector<GLRescaleDropTables>& drops,
    const GLModUpDst*& dst, std::vector<GLDeviceBuffer>& owners) {
    drops.clear();
    const size_t count = units.empty() ? 0 : std::min(kGlMaxDrops, units.size() - 1);
    for (size_t d = 0; d < count; ++d) {
        GLRescaleDropTables& dt = drops.emplace_back();
        dt.position = units.size() - 1 - d;
        dt.limb = units[dt.position];
        dt.modulus = tables.modulus(dt.limb);
        dt.q = static_cast<int32_t>(dt.modulus);
        dt.q_inv = tables.smod(dt.limb).q_inv;
        dt.bconv = std::make_unique<GLModUpDigitTables>(
            tables, std::vector<uint32_t>{dt.limb},
            std::vector<uint32_t>(units.begin(), units.begin() + dt.position));
        dt.q_mod_dst = dt.bconv->source_product_mod_dst();
    }
    std::vector<GLModUpDst> rows;
    for (uint32_t limb : units) rows.push_back(gl_host_make_modup_dst(tables, limb));
    for (uint32_t limb : shadows) rows.push_back(gl_host_make_modup_dst(tables, limb));
    owners.push_back(gl_device_upload(rows.data(), rows.size() * sizeof(GLModUpDst)));
    dst = static_cast<const GLModUpDst*>(owners.back().get());
}

inline std::shared_ptr<GLKeyswitchTables> make_keyswitch_tables(
    const GLNTTTables& tables, const GLKeyswitchGeometry& geometry,
    size_t limb_batches, size_t batch_positions, std::vector<uint32_t> shadows = {}, size_t sprout_bits = 0) {
    auto out = std::make_shared<GLKeyswitchTables>();
    const size_t qc = geometry.q_count(), pc = geometry.p_count(), qp = geometry.qp_count();
    out->q_limbs = geometry.q_limbs;
    out->shadow_limbs = std::move(shadows);
    initialize_rescale_tables(tables, out->q_limbs, out->shadow_limbs,
        out->drop_tables, out->fused_dst, out->device_tables);
    out->digit_tables.resize(geometry.digit_count() * limb_batches);
    out->digit_batch_dst.resize(geometry.digit_count() * limb_batches);
    for (size_t d = 0; d < geometry.digit_count(); ++d) {
        const auto sources = keyswitch_digit_sources(geometry, d);
        for (size_t w = 0; w < limb_batches; ++w) {
            const size_t index = d * limb_batches + w;
            const auto destinations = keyswitch_digit_destinations(geometry, d,
                w * batch_positions, std::min(qp, (w + 1) * batch_positions), &out->digit_batch_dst[index]);
            if (destinations.empty()) continue;
            out->digit_tables[index] = std::make_unique<GLModUpDigitTables>(
                tables, sources, destinations, d == 0 ? sprout_bits : 0);
        }
    }
    for (size_t k = 0; k <= out->drop_tables.size(); ++k) {
        std::vector<uint32_t> sources = geometry.p_limbs;
        for (size_t d = 0; d < k; ++d) sources.push_back(out->drop_tables[d].limb);
        out->moddown_tables[k] = std::make_unique<GLModUpDigitTables>(tables, sources,
            std::vector<uint32_t>(geometry.q_limbs.begin(), geometry.q_limbs.end() - k));
        if (!k) continue;
        std::vector<GLBConvExtra> rows;
        for (size_t d = 0; d < k; ++d) rows.push_back({{}, out->drop_tables[d].modulus >> 1});
        rows.push_back({{}, uint64_t{1} << 30});  // a shrink remainder of up to 31 bits
        out->survivor_tables[k] = std::make_unique<GLModUpDigitTables>(tables, geometry.p_limbs,
            std::vector<uint32_t>(geometry.q_limbs.begin(), geometry.q_limbs.end() - k), 0, rows);
    }
    out->p_mod_q = out->moddown_tables[0]->source_product_mod_dst();
    for (size_t j = 0; j < qc; ++j)
        out->p_mont_q.push_back(gl_host_to_mont_centered(
            out->p_mod_q[j], tables.host_mont(geometry.q_limbs[j])));
    if (out->shadow_limbs.empty()) return out;

    const uint64_t mask = (uint64_t{1} << sprout_bits) - 1;
    const auto product_mod_sprout = [&](const std::vector<uint32_t>& limbs, size_t skip) {
        return product_mod_pow2(limbs.size(), [&](size_t k) { return k == skip ? 1 : tables.modulus(limbs[k]); },
                                sprout_bits);
    };
    out->dhat_mod_sprout.resize(geometry.digit_count());
    for (size_t d = 1; d < geometry.digit_count(); ++d) {
        const auto sources = keyswitch_digit_sources(geometry, d);
        for (size_t i = 0; i < sources.size(); ++i)
            out->dhat_mod_sprout[d].push_back(product_mod_sprout(sources, i));
    }
    // ModDown(keymult + P d) = P^-1 keymult - P^-1 C + d mod 2^sprout_bits: the direct term joins unscaled.
    const uint64_t inv_p = gl_inverse_mod_sprout(tables, geometry.p_limbs, sprout_bits);
    for (size_t i = 0; i < pc; ++i)
        out->phat_mod_sprout.push_back((product_mod_sprout(geometry.p_limbs, i) * inv_p) & mask);
    return out;
}

}  // namespace cuda_gl
