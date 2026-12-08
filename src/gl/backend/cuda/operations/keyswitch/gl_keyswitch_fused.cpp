#include "runtime/gl_device_require.hpp"
#include "gl/encoding/gl_encoding.hpp"

#include "operations/keyswitch/gl_keyswitch_host_utils.hpp"

namespace cuda_gl {
void GLSproutKey::prepare(size_t shadow_count) const {
    gl_device_require(shadow_count > 0 && shadow_count <= shadows.size(), "sprout key: invalid shadow prefix");
    const auto& out = *this;
    const auto& parts = *source_parts;
    const auto& tables = *out.tables;
    const size_t n = tables.n(), phi = tables.phi();
    // The shadow lanes carry P^-1 times the key mod 2^sprout_bits, so a combined accumulator adds its direct term
    // unscaled.
    const uint64_t inv_p = gl_inverse_mod_sprout(tables, out.geometry.p_limbs, out.sprout_bits);
    const uint64_t mask = (uint64_t{1} << out.sprout_bits) - 1;
    const auto scaled = [&](int32_t value) {
        return gl_sprout_center(static_cast<int64_t>((static_cast<uint64_t>(static_cast<int64_t>(value)) * inv_p) & mask),
                                out.sprout_bits);
    };
    std::vector<std::pair<size_t, size_t>> tasks;
    for (size_t d = 0; d < out.geometry.digit_count(); ++d)
        for (size_t j = 0; j < shadow_count; ++j)
            if (!(*storage)[d * shadows.size() + j]) tasks.emplace_back(d, j);
    // Every sprout keyswitch calls this; once the planes are up, an empty parallel region would stall the launches.
    if (tasks.empty()) return;
    std::vector<std::vector<int32_t>> staged(tasks.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t t = 0; t < tasks.size(); ++t) {
        const auto [d, j] = tasks[t];
        auto& staging = staged[t];
        staging.resize(4 * plane_words);
        const uint32_t limb = out.shadows[j];
        for (size_t comp = 0; comp < 2; ++comp) {
            const auto& re = comp == 0 ? parts[d].b_re : parts[d].a_re;
            const auto& im = comp == 0 ? parts[d].b_im : parts[d].a_im;
            GLSplitPoly2D poly(n, phi);
            for (size_t idx = 0; idx < out.plane_words; ++idx) {
                const auto uv = signed_to_split({scaled(re[idx]), scaled(im[idx])}, tables.split_info(limb));
                poly.u.data[idx] = uv.first;
                poly.v.data[idx] = uv.second;
            }
            gl_transform_slice_domain_inplace(tables.host_plan(limb), poly.u, poly.v, GLDomain::Coeff, GLDomain::EvalXW);
            for (size_t uv = 0; uv < 2; ++uv) {
                const auto& plane = uv == 0 ? poly.u : poly.v;
                for (size_t x = 0; x < n; ++x)
                    for (size_t w = 0; w < phi; ++w)
                        staging[(comp * 2 + uv) * plane_words + w * n + x] = gl_host_to_mont_centered(
                            plane.data[x * phi + w], tables.host_mont(limb));
            }
        }
    }
    for (size_t t = 0; t < tasks.size(); ++t)
        (*storage)[tasks[t].first * shadows.size() + tasks[t].second] =
            gl_device_upload_persistent(staged[t].data(), staged[t].size() * sizeof(int32_t));
}

GLSproutKey::GLSproutKey(
    const GLNTTTables& tables, GLKeyswitchGeometry geometry,
    std::vector<uint32_t> shadows, size_t sprout_bits, const GLKeyswitchKey& key,
    const MyVector<GLSproutKeyPart>& parts, const GLSproutKey* shared)
    : tables(&tables), geometry(std::move(geometry)), shadows(std::move(shadows)),
      sprout_bits(sprout_bits), plane_words(tables.n() * tables.phi()), key(&key), source_parts(&parts) {
    if (!sprout_bits || sprout_bits > 31 || parts.size() < this->geometry.digit_count())
        throw std::invalid_argument("GLSproutKey: invalid sprout_bits/part count");
    for (size_t d = 0; d < this->geometry.digit_count(); ++d) {
        const auto& p = parts[d];
        if (p.b_re.size() != plane_words || p.b_im.size() != plane_words ||
            p.a_re.size() != plane_words || p.a_im.size() != plane_words)
            throw std::invalid_argument("GLSproutKey: plane shape mismatch");
    }
    if (shared) {
        gl_device_require(shared->source_parts == source_parts && shared->tables == this->tables &&
            shared->sprout_bits == sprout_bits && shared->shadows == this->shadows &&
            shared->geometry.p_limbs == this->geometry.p_limbs, "incompatible shared sprout key");
        storage = shared->storage;
        owns_storage = false;
    } else storage = std::make_shared<std::vector<GLDeviceBuffer>>(parts.size() * this->shadows.size());
}

}  // namespace cuda_gl
