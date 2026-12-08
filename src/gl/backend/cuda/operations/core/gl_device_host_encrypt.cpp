#include "runtime/gl_device_require.hpp"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_memory.hpp"
#include "runtime/gl_device_plane_ops.hpp"
#include "operations/core/gl_device_api.hpp"

#include "gl/context/gl_context.hpp"
#include "gl/encoding/gl_encoding.hpp"
#include "math/ntt.hpp"
#include "math/modarith.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <tuple>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cuda_gl {
namespace {

template <typename CoefficientAt>
void encode_coeff_slice(
    const MyVector<GLPoly3D*>& destinations,
    const MyVector<const GLSplitModulusInfo*>& splits,
    CoefficientAt&& coefficient_at, size_t y,
    size_t shadow_begin = ~size_t{0}, size_t sprout_bits = 0) {
    const size_t n = destinations.front()->n;
    const size_t phi = destinations.front()->phi_p;
    const size_t row = n * phi;
    const bool shadows = shadow_begin < destinations.size();
    thread_local std::vector<int64_t> words;
    words.resize((shadows ? 4 : 2) * row);
    int64_t* const real = words.data();
    int64_t* const imag = real + row;
    for (size_t x = 0; x < n; ++x)
        for (size_t w = 0; w < phi; ++w)
            std::tie(real[x * phi + w], imag[x * phi + w]) = coefficient_at((x * n + y) * phi + w);
    if (shadows)
        for (size_t i = 0; i < 2 * row; ++i) real[2 * row + i] = gl_sprout_center(real[i], sprout_bits);
    for (size_t slot = 0; slot < destinations.size(); ++slot) {
        const int64_t* source = slot < shadow_begin ? real : real + 2 * row;
        signed_to_split_n(source, source + row, destinations[slot]->u_slices[y].data.data(),
                          destinations[slot]->v_slices[y].data.data(), row, *splits[slot]);
    }
}

std::unique_ptr<GLDevicePoly3D> append_upload(
    GLDeviceContext& ctx, std::span<const GLPoly3D> polys,
    std::vector<GLPlaneUpload>& jobs,
    size_t unit_count = ~size_t{0}, size_t table_base = 0) {
    if (polys.empty()) return {};
    auto out = std::make_unique<GLDevicePoly3D>(ctx.n(), ctx.phi(), polys.size(), ctx.n());
    for (size_t slot = 0; slot < polys.size(); ++slot) {
        const size_t table = slot < unit_count ? table_base + slot
            : ctx.shadow_table_base() + slot - unit_count;
        for (size_t part = 0; part < GLDevicePoly3D::kPartCount; ++part)
            jobs.push_back({&polys[slot], part, out->plane(slot, part), ctx.tables().host_mont(table)});
    }
    return out;
}

}  // namespace

GLDevicePlaintext GLDeviceContext::encode(const MyVector<Matrix>& input, size_t level,
                                          long double scale, GLDomain domain) {
    gl_device_require(level <= max_level(), "GLDeviceContext::encode: level above max_level()");
    if (scale == 0.0L) scale = params().getScale();
    gl_device_require(scale > 0.0L && std::isfinite(scale), "GLDeviceContext::encode: invalid scale");
    gl_device_require(domain == GLDomain::EvalXYW || domain == GLDomain::EvalXW,
        "GLDeviceContext::encode: plaintexts are EvalXYW or EvalXW");
    const bool rows = input.size() == phi() &&
        std::all_of(input.begin(), input.end(), [&](const Matrix& m) {
            return m.size() == n() && std::all_of(m.begin(), m.end(), [](const auto& r) { return r.size() == 1; });
        });
    const int broadcast = rows ? 1
        : input.size() == phi() && std::all_of(input.begin(), input.end(), [&](const Matrix& m) { return m == input[0]; }) ? 2
        : 0;
    const auto values = gl_quantize_coefficients(
        gl_encode_clear_coefficients(host(), input, GLMessageEncodingState::xyw()), scale);
    const size_t units = level + 1;
    const size_t shadows = units >= 3 ? shadow_count() : 0;
    const size_t slots = units + shadows;
    MyVector<GLPoly3D> polys;
    polys.reserve(slots);
    MyVector<GLPoly3D*> destinations;
    MyVector<const GLSplitModulusInfo*> splits;
    MyVector<const GLNTTPlan*> plans;
    for (size_t slot = 0; slot < slots; ++slot) {
        polys.emplace_back(n(), phi(), false);
        destinations.push_back(&polys.back());
        splits.push_back(slot < units ? &host().bases.q.splits[slot]
            : &host().bases.sprout.splits[slot - units]);
        plans.push_back(slot < units ? &host().bases.q.plans[slot]
            : &host().bases.sprout.plans[slot - units]);
    }
    // Three Q primes reconstruct every quantized int64 exactly.
#pragma omp parallel for schedule(static)
    for (size_t y = 0; y < n(); ++y)
        encode_coeff_slice(destinations, splits, [&](size_t i) { return values[i]; }, y,
            units, params().getSproutConfig().top_sprout_bits);
    gl_transform_poly3d_batch_domain_inplace(plans, destinations, GLDomain::Coeff, domain);
    GLDevicePlaintext pt;
    pt.level = level;
    pt.scale = scale;
    pt.domain = domain;
    pt.broadcast = broadcast;
    if (broadcast) {
        const size_t kept = rows ? phi() : n(), spread = rows ? n() : phi();
        const auto at = [&](size_t j, size_t k) { return rows ? k * phi() + j : j * phi() + k; };
        pt.poly = std::make_unique<GLDevicePoly3D>(n(), rows ? phi() : 1, units, rows ? 1 : n());
        if (shadows) pt.shadow = std::make_unique<GLDevicePoly3D>(n(), rows ? phi() : 1, shadows, rows ? 1 : n());
        std::vector<int32_t> compact(n() * kept);
        for (size_t slot = 0; slot < slots; ++slot) {
            const size_t limb = slot < units ? slot : shadow_table_base() + slot - units;
            const auto& mont = tables().host_mont(limb);
            for (size_t part = 0; part < 2; ++part) {
                const auto& slices = part ? polys[slot].v_slices : polys[slot].u_slices;
                bool varies = false;
#pragma omp parallel for schedule(static) reduction(|| : varies)
                for (size_t y = 0; y < n(); ++y)
                    for (size_t j = 0; j < kept; ++j) {
                        const uint32_t v = slices[y].data[at(j, 0)] % mont.q;
                        for (size_t k = 1; k < spread; ++k) varies |= slices[y].data[at(j, k)] % mont.q != v;
                        compact[y * kept + j] = gl_host_to_mont_centered(v, mont);
                    }
                gl_device_require(!varies, "broadcast plaintext lost its invariance during encoding");
                auto* dst = slot < units ? pt.poly->plane(slot, part) : pt.shadow->plane(slot - units, part);
                GL_CUDA_CHECK(cudaMemcpy(dst, compact.data(), compact.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            }
        }
        return pt;
    }
    std::vector<GLPlaneUpload> jobs;
    pt.poly = append_upload(*this, std::span(polys).first(units), jobs);
    pt.shadow = append_upload(*this, std::span(polys).subspan(units), jobs,
        shadows, shadow_table_base());
    gl_device_upload_planes_u32(jobs);
    return pt;
}

GLDevicePlaintext GLDeviceContext::encode_slice(const MyVector<MyVector<Complex>>& columns, size_t level,
                                                long double scale) {
    const size_t n = n_, phi = this->phi(), row = n * phi;
    gl_device_require(level <= max_level() && columns.size() == phi && scale > 0.0L,
                      "GLDeviceContext::encode_slice: invalid level, column count or scale");
    const auto& perm = host().perm_5powers_to_linear;
    MyVector<Complex> values(row);
    for (size_t w = 0; w < phi; ++w)
        for (size_t x = 0; x < n; ++x) values[perm[x] * phi + w] = columns[w].at(x);
    gl_clear_inverse(host(), values, 1, phi, GLMessageEncodingState::xw());
    const auto rounded = gl_quantize_coefficients(values, scale);
    const size_t units = level + 1, shadows = params().getSproutBits(level) ? shadow_count() : 0;
    std::vector<int64_t> words(4 * row);
    for (size_t i = 0; i < row; ++i) std::tie(words[i], words[row + i]) = rounded[i];
    // A product only needs the plaintext modulo the level's sprout.
    const size_t sprout_bits = params().getSproutBits(level);
    for (size_t i = 0; shadows && i < 2 * row; ++i) words[2 * row + i] = gl_sprout_center(words[i], sprout_bits);
    GLDevicePlaintext pt;
    pt.level = level;
    pt.scale = scale;
    pt.domain = GLDomain::EvalXW;
    pt.sprout_bits = static_cast<double>(sprout_bits);
    pt.poly = std::make_unique<GLDevicePoly3D>(n, phi, units, 1);
    if (shadows) pt.shadow = std::make_unique<GLDevicePoly3D>(n, phi, shadows, 1);
    const GLDeviceBuffer staging = gl_device_make_buffer(row * sizeof(uint32_t), cudaStreamPerThread);
    for (size_t slot = 0; slot < units + shadows; ++slot) {
        const bool sprout = slot >= units;
        const GLSplitModulusInfo& split = sprout ? host().bases.sprout.splits[slot - units]
                                                 : host().bases.q.splits[slot];
        GLPoly2D u(n, phi, false), v = u;
        const int64_t* source = words.data() + (sprout ? 2 * row : 0);
        signed_to_split_n(source, source + row, u.data.data(), v.data.data(), row, split);
        gl_transform_slice_domain_inplace(sprout ? host().bases.sprout.plans[slot - units]
                                                 : host().bases.q.plans[slot],
                                          u, v, GLDomain::Coeff, GLDomain::EvalXW);
        const uint64_t q = tables().host_mont(sprout ? shadow_table_base() + slot - units : slot).q;
        for (size_t part = 0; part < 2; ++part) {
            GL_CUDA_CHECK(cudaMemcpyAsync(staging.get(), (part ? v : u).data.data(), row * sizeof(uint32_t),
                                          cudaMemcpyHostToDevice, cudaStreamPerThread));
            gl_device_transfer_transpose(true, staging.get(),
                                         sprout ? pt.shadow->plane(slot - units, part) : pt.poly->plane(slot, part),
                                         n, phi, 1, q);
        }
    }
    GL_CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return pt;
}

GLDeviceCiphertext GLDeviceContext::upload(GLHostCiphertext&& host) {
    const auto& [components, level, exact_scale, host_scale, message_encoding, sprout_bits] = host;
    const size_t shadows = sprout_bits == 0 ? 0 : shadow_count();
    gl_device_require(components.size() == 2, "GLDeviceContext::encrypt_u32: invalid compact component geometry");
    const size_t limbs = level + 1;
    const size_t slots = limbs + shadows;
    gl_device_require(!(limbs > q_moduli().size()),
        "GLDeviceContext::upload: ciphertext level above max_level()");

    GLDeviceCiphertext out;
    out.level = level;
    out.scale = exact_scale.configured ? exact_scale.value() : host_scale;
    out.sprout_limb_count = shadows;
    out.sprout_bits = sprout_bits;
    out.sprout_segment_bits = sprout_bits;
    out.exact_scale = exact_scale;
    out.shadow_base_slot = shadows == 0 ? 0 : limbs;
    out.shadow_slots = shadows;
    std::vector<GLPlaneUpload> uploads;
    uploads.reserve(components.size() * slots * GLDevicePoly3D::kPartCount);
    out.comps.reserve(components.size());
    for (size_t c = 0; c < components.size(); ++c) {
        gl_device_require<std::runtime_error>(!(components[c].size() < slots),
            "GLDeviceContext::upload: component limb count mismatch");
        out.comps.push_back(append_upload(*this,
            std::span(components[c]).first(slots), uploads, limbs));
    }
    gl_device_upload_planes_u32(uploads);
    out.set_state(GLDomain::EvalXW, message_encoding);
    return out;
}

GLDeviceCiphertext GLDeviceContext::encrypt_u32(const MyVector<Matrix>& input, size_t level,
                                                GLMessageEncodingState message_encoding_state, uint64_t seed,
                                                std::optional<std::uint8_t> requested_sprout_bits,
                                                long double requested_scale) {
    return upload(encrypt_host(input, level, message_encoding_state, seed, requested_sprout_bits, requested_scale));
}

GLHostCiphertext GLDeviceContext::encrypt_host(
    const MyVector<Matrix>& input,
    size_t level,
    GLMessageEncodingState message_encoding_state,
    uint64_t seed,
    std::optional<std::uint8_t> requested_sprout_bits,
    long double requested_scale) {
    const GLParams& params = host().params;
    gl_device_require(!(level > params.getMaxLevel()), "GPU host encryptor level exceeds the context");
    const size_t sprout_bits = requested_sprout_bits.value_or(params.getSproutBits(level));
    int exponent = 0;
    const bool pow2 = requested_scale == 0.0L || std::frexp(requested_scale, &exponent) == 0.5L;
    const GLExactScale exact_scale = requested_scale == 0.0L
        ? GLExactScale::pow2(static_cast<int64_t>(params.getLogScale()))
        : pow2 ? GLExactScale::pow2(exponent - 1) : GLExactScale{};
    const long double scale = requested_scale == 0.0L ? exact_scale.value() : requested_scale;
    auto [b, a] = gl_encrypt(host(), input, message_encoding_state, scale, level + 1, sprout_bits, seed);
    return {{std::move(b), std::move(a)}, level, exact_scale, scale, message_encoding_state,
            static_cast<std::uint8_t>(sprout_bits)};
}

}  // namespace cuda_gl
