#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <numeric>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "runtime/cuda_check.cuh"
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/keyswitch/gl_device_keyswitch.hpp"
#include "operations/keyswitch/gl_keyswitch_host_utils.hpp"

#include "gl/context/gl_context.hpp"

namespace cuda_gl {
namespace {

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("cuda_gl: " + what);
}

const char* op_name(GLDeviceContext::SigmaOp op) {
    constexpr const char* names[] = {"conjugate", "slotwise_conjugate", "rotate_x", "rotate_w"};
    return names[static_cast<int>(op)];
}

bool is_conjugation(GLDeviceContext::SigmaOp op) {
    return op == GLDeviceContext::SigmaOp::Conjugate ||
           op == GLDeviceContext::SigmaOp::SlotwiseConjugate;
}

GLDeviceContext::SigmaOp key_material_op(GLDeviceContext::SigmaOp op) {
    return op == GLDeviceContext::SigmaOp::SlotwiseConjugate
        ? GLDeviceContext::SigmaOp::Conjugate
        : op;
}

template <class Map, class Key, class Factory>
auto& cached_operation(GLDeviceContext& ctx, const char* resource, Map& cache, const Key& key, Factory&& factory) {
    auto it = cache.find(key);
    if (it != cache.end()) return *it->second;
    ctx.require_preparing(resource);
    auto built = factory();
    return *cache.emplace(key, std::move(built)).first->second;
}

template <class T, class Factory>
T& cached_level(GLDeviceContext& ctx, const char* resource, std::vector<std::unique_ptr<T>>& cache,
                size_t level,
                size_t cache_size,
                Factory&& factory) {
    if (level >= cache_size) fail(std::string(resource) + ": level above max_level()");
    if (level >= cache.size() || !cache[level]) ctx.require_preparing(resource);
    if (cache.size() < cache_size) cache.resize(cache_size);
    if (cache[level] == nullptr) cache[level] = factory();
    return *cache[level];
}

std::vector<uint32_t> basis_indices(size_t count, size_t base = 0) {
    std::vector<uint32_t> limbs(count);
    std::iota(limbs.begin(), limbs.end(), static_cast<uint32_t>(base));
    return limbs;
}

std::vector<uint32_t> shadow_limbs(const GLDeviceContext& ctx) {
    return basis_indices(ctx.shadow_count(), ctx.shadow_table_base());
}

void validate_sprout_keyswitch_request(const GLDeviceContext& ctx,
                                   size_t level,
                                   const char* operation,
                                   size_t sprout_bits) {
    if (level > ctx.max_level() ||
        sprout_bits == 0 || sprout_bits > 31) {
        fail(std::string(operation) + ": invalid context/level/sprout_bits");
    }
}

int64_t key_code(GLDeviceContext::SigmaOp op, int64_t step, size_t n) {
    return is_conjugation(op) ? -1 : op == GLDeviceContext::SigmaOp::RotateW ? int64_t(n) * step : step;
}

size_t w_bank_level(const GLDeviceContext& ctx) {
    if (ctx.desc().prepared_level) return *ctx.desc().prepared_level;
    if (!ctx.desc().bootstrap_mult_levels) return ctx.desc().level_q_counts.back() - 1;
    return ctx.max_level();
}

int64_t normalized_step(const GLDeviceContext& ctx, GLDeviceContext::SigmaOp op, int64_t step) {
    if (is_conjugation(op)) return 0;
    const bool x = op == GLDeviceContext::SigmaOp::RotateX;
    const int64_t modulus = static_cast<int64_t>(x ? ctx.n() : ctx.phi());
    const auto normalize = [&](int64_t s) { return (s % modulus + modulus) % modulus; };
    const int64_t norm = normalize(step);
    if (norm == 0)
        fail(std::string(op_name(op)) + ": identity rotation (step " + std::to_string(step) + " == 0 mod " +
             std::to_string(modulus) + ") has no switching key");
    for (const int64_t s : x ? ctx.desc().x_rot : ctx.desc().w_rot)
        if (normalize(s) == norm) return norm;
    const int64_t baby = static_cast<int64_t>(ctx.desc().bootstrap_w_bsgs_baby_step_count);
    if (!x && ctx.desc().enable_w_rotation_keys && baby && (norm < baby || norm % baby == 0)) return norm;
    fail(std::string(op_name(op)) + ": no switching key for step " + std::to_string(step) + " (normalized " +
         std::to_string(norm) + "); GLParamsConfig::" + (x ? "x_rotations" : "w_rotations") +
         " must list it at context construction");
}

// Q position == table limb == key index; the P positions follow max_q.
std::vector<size_t> key_index(const GLDeviceContext& ctx, const GLKeyswitchGeometry& geom) {
    std::vector<size_t> index(geom.qp_count());
    std::iota(index.begin(), index.begin() + geom.q_count(), size_t{0});
    std::iota(index.begin() + geom.q_count(), index.end(), ctx.max_level() + 1);
    return index;
}

template <typename CpuPart>
std::unique_ptr<GLKeyswitchKey> build_key(
    GLDeviceContext& ctx,
    const GLKeyswitchGeometry& geom,
    const MyVector<CpuPart>& cpu_key,
    const char* who) {
    const size_t digits = geom.digit_count();
    if (cpu_key.size() < digits) {
        fail(std::string(who) + ": CPU key has " +
             std::to_string(cpu_key.size()) + " partitions, geometry needs " +
             std::to_string(digits));
    }
    std::vector<const CpuPart*> parts;
    parts.reserve(digits);
    for (size_t d = 0; d < digits; ++d) {
        parts.push_back(&cpu_key[d]);
    }
    return std::make_unique<GLKeyswitchKey>(
        ctx.tables(), geom, parts, key_index(ctx, geom));
}

std::unique_ptr<GLKeyswitchKey> project_key(const GLKeyswitchGeometry& geom,
    const GLKeyswitchKey& source, const GLKeyswitchGeometry& source_geom) {
    if (geom.p_count() != source_geom.p_count() ||
        geom.digit_count() > source_geom.digit_count())
        fail("shared key geometry mismatch");
    std::map<uint32_t, size_t> source_position;
    for (size_t pos = 0; pos < source_geom.qp_count(); ++pos) source_position[source_geom.key_limb(pos)] = pos;
    std::vector<size_t> map(geom.qp_count());
    for (size_t pos = 0; pos < map.size(); ++pos) {
        const auto it = source_position.find(geom.key_limb(pos));
        if (it == source_position.end()) fail("shared key basis position mismatch");
        map[pos] = it->second;
    }
    for (size_t digit = 0; digit < geom.digit_count(); ++digit) {
        const auto& full = source_geom.digits[digit];
        for (const uint32_t pos : geom.digits[digit])
            if (std::find(full.begin(), full.end(), map[pos]) == full.end())
                fail("lower-level key gadget is not a source subset");
    }
    return std::make_unique<GLKeyswitchKey>(source, geom.digit_count(), map);
}

// Lower-level views tie to one owning key, so P offsets are never read through an intermediate view.
template <class SourceKey, class CpuKey>
std::unique_ptr<GLKeyswitchKey> build_or_project_key(
    GLDeviceContext& ctx, size_t level, size_t source_level,
    SourceKey&& source_key, CpuKey&& cpu_key, const char* who, bool full_p = false) {
    if (ctx.main_table_limb(level) > source_level) fail(std::string(who) + ": level " + std::to_string(level) + " exceeds declared maximum " + std::to_string(source_level));
    const auto geom = gl_device_keyswitch_geometry(ctx, level, full_p);
    if (ctx.chain_output_level()) {
        GLChainScope main(ctx, 0);
        const GLKeyswitchKey& source = source_key(source_level);
        return project_key(geom, source,
            gl_device_keyswitch_geometry(ctx, source.qp_count() - ctx.p_moduli().size() - 1, true));
    }
    // The host key for this P count sits at the highest level at most source_level using that count.
    while (!full_p && ctx.params().getKeyswitchPCount(source_level) != geom.p_count()) --source_level;
    if (level < source_level)
        return project_key(geom, source_key(source_level), gl_device_keyswitch_geometry(ctx, source_level, full_p));
    return build_key(ctx, geom, cpu_key(geom.p_count()), who);
}

}  // namespace

GLKeyswitchGeometry gl_device_keyswitch_geometry(const GLDeviceContext& ctx, size_t level, bool full_p) {
    if (level > ctx.max_level()) {
        fail("keyswitch geometry: level above max_level()");
    }
    const size_t max_limbs = ctx.max_level() + 1;
    const size_t limbs = level + 1;
    // A chain view's levels sit at the top, where every keyswitch spans P.
    const size_t p_count = full_p || ctx.chain_output_level() ? ctx.params().getKSAuxModuli().size()
                                                              : ctx.params().getKeyswitchPCount(level);

    GLKeyswitchGeometry geom;
    geom.q_limbs = basis_indices(limbs);
    geom.p_limbs = basis_indices(p_count, max_limbs);
    if (!ctx.chain_output_level()) {
        geom.digits = gl_hybrid_gadget_digits(ctx.params(), limbs);
        return geom;
    }
    std::map<uint32_t, uint32_t> position;
    for (size_t pos = 0; pos < geom.qp_count(); ++pos) {
        geom.key_limbs.push_back(ctx.main_table_limb(geom.table_limb(pos)));
        if (pos < limbs) position[geom.key_limbs.back()] = static_cast<uint32_t>(pos);
    }
    // Key digit d serves geometry digit d, so only trailing digits may vanish.
    bool ended = false;
    for (const auto& digit : gl_hybrid_gadget_digits(ctx.params(), ctx.params().getModuli().size())) {
        std::vector<uint32_t> kept;
        for (const uint32_t limb : digit)
            if (const auto it = position.find(limb); it != position.end()) kept.push_back(it->second);
        if (!kept.empty() && ended) fail("keyswitch geometry: a chain view skips a whole digit");
        ended = kept.empty();
        if (!ended) geom.digits.push_back(std::move(kept));
    }
    return geom;
}

const GLDeviceContext::SigmaLut& GLDeviceContext::sigma_lut(SigmaOp op, int64_t step) {
    if (op == SigmaOp::SlotwiseConjugate) return sigma_lut(SigmaOp::Conjugate, 0);
    const int64_t norm = normalized_step(*this, op, step);
    const auto key = std::make_pair(static_cast<int>(op), norm);
    if (const auto it = impl_->sigma_luts.find(key); it != impl_->sigma_luts.end()) return *it->second;

    require_preparing("sigma permutation");
    const size_t lines = phi_ * n_;
    auto lut = std::make_unique<SigmaLut>();
    lut->line_count = lines;
    const GLSlotMap& map = cpu_context_->rotations.sigma.at(key_code(op, norm, n_));
    std::vector<uint32_t> host(lines);
    for (size_t part = 0; part < GLDevicePoly3D::kPartCount; ++part) {
        for (size_t w = 0; w < phi_; ++w)
            for (size_t x = 0; x < n_; ++x)
                host[w * n_ + x] = uint32_t(map.w[w] * n_ + map.x[part][x]) | ((part ^ map.swap) ? kSigmaPartBit : 0u);
        lut->code_owner[part] = gl_device_upload(host.data(), lines * sizeof(uint32_t));
        lut->code[part] = static_cast<uint32_t*>(lut->code_owner[part].get());
    }
    return *impl_->sigma_luts.emplace(key, std::move(lut)).first->second;
}

GLKeyswitchData& GLDeviceContext::keyswitch_at(
    size_t level, size_t extent, size_t sprout_bits, bool big, bool w_bsgs) {
    big = big && !sprout_bits;
    if (sprout_bits) validate_sprout_keyswitch_request(*this, level, "keyswitch_at", sprout_bits);
    if (level > max_level() || extent == 0 || extent > n_ || n_ % extent != 0 || (sprout_bits && w_bsgs))
        fail("keyswitch_at: invalid level, Y extent or driver");
    const bool galois = extent == n_ && !sprout_bits && !w_bsgs;
    const bool tiles = big && extent != n_;
    const size_t limb_batches = sprout_bits || w_bsgs ? 0 : galois || tiles ? 1 : 0;
    return cached_operation(*this, __func__, impl_->chain->keyswitch,
        std::make_tuple(level, extent, sprout_bits, big, w_bsgs), [&] {
            const auto geom = w_bsgs ? gl_device_w_bsgs_geometry(*this, level) : gl_device_keyswitch_geometry(*this, level, big);
            auto data = make_keyswitch_data(tables(), geom,
                scratch(), transient_budget(), extent, limb_batches, (big || galois) && !tiles,
                &impl_->chain->keyswitch_tables[{level, sprout_bits, geom.p_count()}],
                sprout_bits ? GLKeyswitchSprout{shadow_limbs(*this), sprout_bits} : GLKeyswitchSprout{},
                tiles);
            auto& constants = impl_->chain->rational_rescale_caches[{level, sprout_bits, geom.p_count()}];
            if (!constants) constants = data->rational_rescale_cache;
            data->rational_rescale_cache = constants;
            if (galois) {
                const auto& slots = cpu_context_->rotations.diagonal_y_slots;
                if (slots.size() != 2 * n_ * n_ || n_ > 256) fail("keyswitch_at: Galois diagonal slots are missing");
                if (!impl_->galois_diagonals) {
                    const std::vector<uint8_t> host(slots.begin(), slots.end());
                    impl_->galois_diagonals = gl_device_upload(host.data(), host.size());
                }
                data->galois = &keyswitch_at(level, gl_device_keyswitch_tile(*this, level, 0), 0, true);
                data->diagonals = static_cast<const uint8_t*>(impl_->galois_diagonals.get());
                data->scratch_bytes = data->acc_planes * data->elems * sizeof(int32_t) + data->galois->scratch_bytes;
            }
            return data;
        });
}

GLScratchStack& GLDeviceContext::scratch() { return impl_->scratch; }

GLDeviceBuffer GLDeviceContext::graph_scratch(size_t bytes) {
    if (impl_->graph_scratch_bytes < bytes) {
        impl_->graph_scratch.reset();  // the old region first, so the pool can reuse it
        impl_->graph_scratch = gl_device_make_buffer(bytes, cudaStreamPerThread);
        impl_->graph_scratch_bytes = bytes;
    }
    return impl_->graph_scratch;
}

size_t GLDeviceContext::graph_scratch_bytes() const { return impl_->graph_scratch_bytes; }

const GLKeyswitchKey& GLDeviceContext::op_key(SigmaOp op, int64_t step, size_t level) {
    const int64_t norm = normalized_step(*this, op, step);
    const SigmaOp material_op = key_material_op(op);
    if (main_table_limb(level) > params().smallKeyLevel(key_code(material_op, norm, n_)))
        fail("automorphism exceeds its declared key maximum");
    const auto key = std::make_tuple(static_cast<int>(material_op), norm, level);
    return cached_operation(*this, __func__, impl_->chain->op_keys, key, [&] {
        const auto geom = gl_device_keyswitch_geometry(*this, level);
        if (material_op == SigmaOp::RotateW && desc().enable_w_rotation_keys && level <= w_bank_level(*this) &&
            (norm < int64_t(desc().bootstrap_w_bsgs_baby_step_count) || norm % desc().bootstrap_w_bsgs_baby_step_count == 0) &&
            geom.p_count() == w_rotation_keys().p_count())
            return w_rotation_keys().full_key_for_rotation(static_cast<size_t>(norm), geom);
        return build_or_project_key(*this, level, params().smallKeyLevel(key_code(material_op, norm, n_)),
            [&](size_t top) -> const auto& { return op_key(material_op, norm, top); },
            [&](size_t p) -> const auto& { return cpu_context_->small_key(key_code(material_op, norm, n_), p).w32; },
            op_name(material_op));
    });
}

const GLKeyswitchKey& GLDeviceContext::relin_key(size_t level) {
    return cached_level(*this, __func__, impl_->chain->relin_keys, level, max_level() + 1, [&] {
        return build_or_project_key(*this, level, params().smallKeyLevel(-2),
            [&](size_t top) -> const auto& { return relin_key(top); },
            [&](size_t p) -> const auto& { return cpu_context_->small_key(-2, p).w32; }, "relin");
    });
}

GLKeyswitchGeometry gl_device_dense_to_sparse_geometry(const GLDeviceContext& ctx) {
    const size_t max_q = ctx.max_level() + 1;
    const size_t q_units = ctx.d2s_q_units();
    GLKeyswitchGeometry geom;
    geom.q_limbs = basis_indices(q_units);
    geom.p_limbs = basis_indices(kGlDenseToSparsePUnits, max_q);
    geom.digits.resize(q_units);
    for (size_t d = 0; d < q_units; ++d) {
        geom.digits[d].push_back(static_cast<uint32_t>(d));
    }
    return geom;
}

GLKeyswitchData& GLDeviceContext::dense_to_sparse_keyswitch_at(
    size_t y_extent) {
    const size_t extent = y_extent;
    if (extent == 0 || extent > n_ || n_ % extent != 0 ||
        (extent & (extent - 1)) != 0) {
        fail("dense_to_sparse_keyswitch_at: invalid Y extent");
    }
    return cached_operation(
        *this, __func__, impl_->dense_to_sparse_keyswitch_drivers, extent, [&] {
            return make_keyswitch_data(tables(), gl_device_dense_to_sparse_geometry(*this), impl_->scratch,
                transient_budget(), extent);
        });
}

const GLKeyswitchKey& GLDeviceContext::dense_to_sparse_key() {
    if (impl_->dense_to_sparse_key == nullptr) {
        require_preparing("dense-to-sparse key");
        const auto& cpu_key = cpu_context_->keys.dense_to_sparse;
        if (cpu_key.size() != d2s_q_units())
            fail("dense_to_sparse_key: CPU key has " + std::to_string(cpu_key.size()) + " partitions, the entry "
                 "geometry needs one per digit");
        const GLKeyswitchGeometry geom = gl_device_dense_to_sparse_geometry(*this);
        impl_->dense_to_sparse_key = build_key(*this, geom, cpu_key, "dense-to-sparse");
    }
    return *impl_->dense_to_sparse_key;
}

const GLKeyswitchKey& GLDeviceContext::conj_transpose_key(size_t level) {
    if (!desc_.conjugate_transpose_key_level.has_value()) {
        fail("conj_transpose_key: GLParamsConfig did not request a big key");
    }
    if (level > *desc_.conjugate_transpose_key_level) {
        fail("conj_transpose_key: requested level exceeds generated key support");
    }
    auto& key = cached_level(*this, __func__, impl_->chain->conj_transpose_keys, level, max_level() + 1, [&] {
        const size_t top = *desc_.conjugate_transpose_key_level;
        return build_or_project_key(*this, level, top,
            [&](size_t) -> const auto& { return conj_transpose_key(top); },
            [&](size_t) -> const auto& { return cpu_context_->keys.syinv; },
            "conjugate transpose", true);
    });
    if (!key.seeded()) fail("conj_transpose_key: expected a seed-authoritative big SYinv key");
    return key;
}

namespace {
GLKeyswitchGeometry bootstrap_transpose_geometry(const GLDeviceContext& ctx, bool sparse, bool extended = false) {
    auto geom = gl_device_keyswitch_geometry(ctx, sparse ? ctx.max_level() : ctx.params().stc_transpose_q_count - 1, true);
    geom.p_limbs.resize(sparse ? ctx.params().cts_aks_p_count + (extended ? ctx.params().slice_x_p_count : 0)
                              : ctx.params().stc_transpose_p_count);
    if (!geom.key_limbs.empty()) geom.key_limbs.resize(geom.qp_count());
    geom.digits = {basis_indices(geom.q_count())};
    return geom;
}
}

const GLKeyswitchKey& GLDeviceContext::bootstrap_transpose_key(bool sparse) {
    auto& key = impl_->chain->bootstrap_transpose_keys[sparse];
    if (!key) {
        require_preparing(__func__);
        const auto geom = bootstrap_transpose_geometry(*this, sparse, true);
        if (chain_output_level()) {
            GLChainScope main(*this, 0);
            key = project_key(geom, bootstrap_transpose_key(sparse), bootstrap_transpose_geometry(*this, sparse, true));
        } else key = build_key(*this, geom, (sparse ? cpu_context_->keys.cts_aks : cpu_context_->keys.stc_transpose), "bootstrap transpose");
    }
    return *key;
}

GLKeyswitchData& GLDeviceContext::bootstrap_transpose_driver(bool sparse, size_t extent) {
    const size_t level = sparse ? max_level() : params().stc_transpose_q_count - 1;
    const size_t tile = gl_device_keyswitch_tile(*this, level, 0);
    if (!extent) extent = sparse ? tile : n();
    return cached_operation(*this, __func__, impl_->chain->bootstrap_transpose_drivers,
        std::make_pair(sparse, extent), [&] {
            auto geom = bootstrap_transpose_geometry(*this, sparse);
            if (sparse) geom.digits.clear();
            const bool full = !sparse && extent == n();
            auto driver = make_keyswitch_data(tables(), geom, scratch(), transient_budget(),
                extent, 1, full, nullptr, {}, !full);
            driver->diagonals = static_cast<const uint8_t*>(impl_->galois_diagonals.get());
            if (sparse && n() > 128)
                driver->scratch_bytes = std::max(driver->scratch_bytes, 2 * n() * n() * phi() * sizeof(int32_t));
            if (full) {
                driver->galois = &bootstrap_transpose_driver(false, tile);
                driver->scratch_bytes = driver->acc_planes * driver->elems * sizeof(int32_t) + driver->galois->scratch_bytes;
            }
            (void)rational_rescale_constants(*driver->rational_rescale_cache, tables(), geom.q_limbs,
                driver->prepared->drop_tables, 0, 0, 0, 0, &driver->prepared->p_mod_q);
            seal_rational_rescale_constants(*driver->rational_rescale_cache);
            return driver;
        });
}

const GLKeyswitchKey& GLDeviceContext::ctct_matmul_key(size_t level) {
    if (chain_output_level()) fail("ctct_matmul_key: a bootstrap chain view has no CCMM keys");
    if (!desc_.matmul_relin_key_level.has_value()) {
        fail("ctct_matmul_key: GLParamsConfig did not request the K2 big key");
    }
    if (level > *desc_.matmul_relin_key_level) {
        fail("ctct_matmul_key: requested level exceeds generated key support");
    }
    return cached_level(
        *this, __func__, impl_->chain->ctct_matmul_keys, level, max_level() + 1, [&] {
            const size_t top = *desc_.matmul_relin_key_level;
            return build_or_project_key(*this, level, top,
                [&](size_t) -> const auto& { return ctct_matmul_key(top); },
                [&](size_t) -> const auto& { return cpu_context_->keys.sx_syinv; },
                "ct-ct matmul K2", true);
        });
}

const GLSproutKey& GLDeviceContext::sprout_key(
    int family, int64_t step, size_t level, size_t sprout_bits) {
    validate_sprout_keyswitch_request(*this, level, "sprout_key", sprout_bits);
    if (chain_output_level()) fail("sprout_key: a bootstrap chain view is sprout-free");
    return cached_operation(*this, __func__, impl_->chain->sprout_keys,
        std::make_tuple(family, step, level, sprout_bits), [&] {
            const auto& ordinary = family == -1 ? relin_key(level) : op_key(static_cast<SigmaOp>(family), step, level);
            const auto geom = gl_device_keyswitch_geometry(*this, level);
            const int64_t code = family == -1 ? -2 : key_code(static_cast<SigmaOp>(family), step, n_);
            const auto& parts = cpu_context_->small_key(code, geom.p_count()).sprout;
            const GLSproutKey* shared = nullptr;
            for (const auto& [id, candidate] : impl_->chain->sprout_keys)
                if (candidate->source_parts == &parts && candidate->sprout_bits == sprout_bits &&
                    candidate->geometry.p_limbs == geom.p_limbs) {
                    shared = candidate.get(); break;
                }
            return std::make_unique<GLSproutKey>(tables(), geom, shadow_limbs(*this), sprout_bits, ordinary, parts, shared);
        });
}

const GLSproutKey& GLDeviceContext::sprout_relin_key(size_t level, size_t sprout_bits) {
    return sprout_key(-1, 0, level, sprout_bits);
}

const GLSproutKey& GLDeviceContext::sprout_op_key(
    SigmaOp op, int64_t step, size_t level, size_t sprout_bits) {
    return sprout_key(static_cast<int>(key_material_op(op)), normalized_step(*this, op, step), level, sprout_bits);
}

GLWRotationKeys& GLDeviceContext::w_rotation_keys() {
    if (!desc().enable_w_rotation_keys) {
        fail("w_rotation_keys: W BSGS mode is disabled");
    }
    if (impl_->w_rotation_keys == nullptr) {
        require_preparing("W BSGS key");
        const GLKeyswitchGeometry geom = gl_device_w_bsgs_geometry(*this, w_bank_level(*this));
        const size_t baby = desc().bootstrap_w_bsgs_baby_step_count;
        std::vector<uint16_t> rotation_steps;
        std::vector<const MyVector<GLHybridSwitchKeyPart>*> rotations;
        // W codes n w ascend with w, so the babies stay contiguous.
        for (const auto& [code, map] : host().rotations.sigma) {
            const size_t step = code < int64_t(n_) ? 0 : size_t(code) / n_;
            if (!step || (step >= baby && step % baby)) continue;  // application-only W rotations are not bank entries
            rotation_steps.push_back(static_cast<uint16_t>(step));
            rotations.push_back(&host().small_key(code, geom.p_count()).w32);
        }
        impl_->w_rotation_keys = std::make_unique<GLWRotationKeys>(
            tables(), geom, baby, rotation_steps, rotations, key_index(*this, geom));
    }
    return *impl_->w_rotation_keys;
}

GLKeyswitchGeometry gl_device_w_bsgs_geometry(const GLDeviceContext& ctx, size_t level) {
    auto geom = gl_device_keyswitch_geometry(ctx, level, true);
    geom.p_limbs.resize(gl_device_keyswitch_geometry(ctx, w_bank_level(ctx)).p_count());
    if (!geom.key_limbs.empty()) geom.key_limbs.resize(geom.qp_count());
    return geom;
}

GLRescaleTables& GLDeviceContext::rescale_tables_at(size_t level) {
    if (level > max_level()) fail("rescale_tables_at: level above max_level()");
    return cached_operation(*this, __func__, impl_->chain->rescale_tables, level, [&] {
        return gl_device_make_rescale_tables(tables(), basis_indices(level + 1), shadow_limbs(*this));
    });
}

}  // namespace cuda_gl
