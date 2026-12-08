#include "runtime/gl_device_require.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include <malloc.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <numeric>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "runtime/cuda_check.cuh"

#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/bootstrap/gl_device_evalmod_bootstrap_api.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "operations/keyswitch/gl_device_keyswitch.hpp"
#include "operations/keyswitch/gl_keyswitch_host_utils.hpp"

#include "gl/encoding/gl_encoding.hpp"
#include "gl/parameters/gl_params.hpp"

namespace cuda_gl {

double gl_device_sprout_capacity_bits(const GLDeviceContext& ctx) {
    return static_cast<double>(gl_shadow_capacity_bits(
        ctx.host().params.getShadowModuli()));
}

double gl_device_sprout_product_segment_bits(
    const GLDeviceContext& ctx, double lhs_bits, double rhs_bits, bool y_slices) {
    gl_device_require((lhs_bits >= 0.0) && (rhs_bits >= 0.0) && std::isfinite(lhs_bits) && std::isfinite(rhs_bits),
        "gl_device_sprout_product_segment_bits: invalid operand bound");
    const long double terms =
        static_cast<long double>(y_slices ? 1 : ctx.n()) *
        static_cast<long double>(ctx.n()) *
        static_cast<long double>(2 * ctx.host().params.getP()) * 2.0L;
    return lhs_bits + rhs_bits +
        static_cast<double>(std::log2(terms));
}

double gl_device_sprout_sum_segment_bits(double lhs_bits, double rhs_bits) {
    gl_device_require((lhs_bits >= 0.0) && (rhs_bits >= 0.0) && std::isfinite(lhs_bits) && std::isfinite(rhs_bits),
        "gl_device_sprout_sum_segment_bits: invalid operand bound");
    const double hi = std::max(lhs_bits, rhs_bits);
    const double lo = std::min(lhs_bits, rhs_bits);
    return hi + std::log2(1.0 + std::exp2(lo - hi));
}

bool gl_device_sprout_fits(const GLDeviceContext& ctx, double required_bits) {
    return required_bits == 0.0 || (std::isfinite(required_bits) && required_bits > 0 &&
        gl_sprout_capacity_is_safe(required_bits, gl_device_sprout_capacity_bits(ctx)));
}

void gl_device_require_sprout_capacity(
    const GLDeviceContext& ctx, double required_bits,
    const char* operation) {
    if (required_bits == 0.0) return;
    if (!std::isfinite(required_bits) || required_bits < 0.0) {
        throw std::invalid_argument(
            std::string(operation) + ": invalid sprout segment bound");
    }
    if (!gl_device_sprout_fits(ctx, required_bits)) {
        throw std::invalid_argument(
            std::string(operation) + ": shadow segment needs " +
            std::to_string(required_bits) + " bits, but the configured " +
            std::to_string(ctx.shadow_count()) + "-prime basis holds " +
            std::to_string(gl_device_sprout_capacity_bits(ctx)) +
            " bits of signed exact CRT range; provision more shadow primes or "
            "insert an earlier fold");
    }
}

namespace {

const char* domain_name(GLDomain domain) {
    constexpr const char* names[] = {"Coeff", "EvalW", "EvalX", "EvalXW", "EvalY", "EvalYW", "EvalXY", "EvalXYW"};
    return names[static_cast<int>(domain) & 7];
}

std::string message_state_name(GLMessageEncodingState state) {
    std::string out;
    if (state.x_eval) out += "x";
    if (state.y_eval) out += "y";
    if (state.w_eval) out += "w";
    return out.empty() ? std::string("coeff") : out;
}

std::string state_description(const GLDeviceCiphertext& ct) {
    if (!ct.state_known) return "domain unknown";
    return std::string(domain_name(ct.domain)) + "/" + message_state_name(ct.message_state);
}

}  // namespace

void gl_device_require_state(const GLDeviceCiphertext& ct,
                             GLDomain domain,
                             GLMessageEncodingState message_state,
                             const char* who) {
    if (!ct.state_known) return;
    if (ct.domain != domain || ct.message_state != message_state) {
        throw std::invalid_argument(
            std::string(who) + ": needs " + domain_name(domain) + "/" +
            message_state_name(message_state) + " but the ciphertext holds " +
            state_description(ct));
    }
}

const GLParams& GLDeviceContext::params() const { return cpu_context_->params; }

GLNTTTables& GLDeviceContext::tables() { return *impl_->chain->tables; }
const std::vector<uint64_t>& GLDeviceContext::q_moduli() const { return impl_->chain->q_moduli; }
std::shared_ptr<void>& GLDeviceContext::mod1_k1_cache_slot() { return impl_->chain->mod1_cache; }
void GLDeviceContext::release_replay_programs() {
    impl_->main.mod1_cache.reset();
    for (auto& [level, view] : impl_->views) view->mod1_cache.reset();
}
std::shared_ptr<void>& GLDeviceContext::bootstrap_cache_slot() { return impl_->chain->bootstrap_cache; }
size_t GLDeviceContext::chain_output_level() const { return impl_->chain->output_level; }

uint32_t GLDeviceContext::main_table_limb(uint32_t limb) const {
    const GLChain& c = *impl_->chain;
    if (c.main_limbs.empty()) return limb;
    return limb < c.main_limbs.size() ? c.main_limbs[limb] : limb + static_cast<uint32_t>(c.skipped);
}

std::unique_ptr<GLNTTTables> GLDeviceContext::make_chain_tables(const std::vector<uint32_t>& q_limbs) {
    const GLParams& params = cpu_context_->params;
    std::vector<uint64_t> all;
    std::vector<const GLSplitModulusInfo*> split_views;
    std::vector<const GLNTTPlan*> plan_views;
    const auto append = [&](const auto& moduli, const auto& splits, const auto& plans, size_t i) {
        gl_device_require<std::runtime_error>(i < moduli.size() && i < splits.size() && i < plans.size(),
            "GLDeviceContext: CPU split/plan count mismatch");
        all.push_back(moduli[i]);
        split_views.push_back(&splits[i]);
        plan_views.push_back(&plans[i]);
    };
    for (const uint32_t i : q_limbs)
        append(params.getModuli(), cpu_context_->bases.q.splits, cpu_context_->bases.q.plans, i);
    for (size_t i = 0; i < params.getKSAuxModuli().size(); ++i)
        append(params.getKSAuxModuli(), cpu_context_->bases.p.splits,
               cpu_context_->bases.p.plans, i);
    for (size_t i = 0; i < params.getShadowModuli().size(); ++i)
        append(params.getShadowModuli(), cpu_context_->bases.sprout.splits,
               cpu_context_->bases.sprout.plans, i);
    return std::make_unique<GLNTTTables>(n_, phi() + 1, all, split_views, plan_views);
}

GLChainScope::GLChainScope(GLDeviceContext& ctx, size_t output_level)
    : impl_(*ctx.impl_), previous_(impl_.chain) {
    if (!output_level) {
        impl_.chain = &impl_.main;
        return;
    }
    const auto it = impl_.views.find(output_level);
    if (it == impl_.views.end())
        throw std::invalid_argument("cuda_gl: no prepared bootstrap chain lands on physical level " +
                                    std::to_string(output_level));
    impl_.chain = it->second.get();
}

GLChainScope::~GLChainScope() { impl_.chain = previous_; }

GLDeviceContext::GLDeviceContext(const GLParamsConfig& desc)
    : desc_(desc), impl_(new Impl()) {
    // Host keygen first: a CUDA init started elsewhere overlaps it.
    cpu_context_.reset(new GLHostContext(desc_));
    const auto pool = gl_device_memory_pool_snapshot();
    gl_device_require(pool.supported && pool.cap_bytes != 0, "GLDeviceContext: no device memory pool");
    impl_->transient_budget = pool.cap_bytes / 4;
    const GLParams& cpu_params = cpu_context_->params;
    n_ = cpu_params.getN();
    phi_ = cpu_params.getPhi();
    p_moduli_.assign(cpu_params.getKSAuxModuli().begin(),
                     cpu_params.getKSAuxModuli().end());
    std::vector<uint32_t> identity(cpu_params.getModuli().size());
    std::iota(identity.begin(), identity.end(), 0u);
    impl_->main.tables = make_chain_tables(identity);
    impl_->main.q_moduli.assign(cpu_params.getModuli().begin(), cpu_params.getModuli().end());

    if (!desc_.relin_only && desc_.enable_w_rotation_keys) (void)w_rotation_keys();

    // Largest first: lower big levels project the same key allocation.
    const auto prepare_big = [&](auto requests, bool matmul) {
        std::stable_sort(requests.begin(), requests.end(),
            [](const auto& a, const auto& b) { return a.level > b.level; });
        for (const auto& r : requests) {
            if (matmul) gl_device_prepare_ctct_matmul(*this, r.level, r.sprout_bits);
            else gl_device_prepare_conjugate_transpose(*this, r.level, r.sprout_bits);
        }
    };
    prepare_big(desc_.ctct_matmul_levels, true);
    prepare_big(desc_.conj_transpose_levels, false);
    if (desc_.conjugate_transpose_key_level || desc_.matmul_relin_key_level)
        (void)tau_tables();

    std::map<size_t, std::set<size_t>> graft_levels;
    if (!desc_.bootstrap_mult_levels) {
        for (size_t level = 0; level <= max_level(); ++level)
            graft_levels[level].insert(cpu_params.getSproutBits(level));
    } else {
        for (size_t i = 0; i < desc_.level_q_counts.size(); ++i)
            graft_levels[desc_.level_q_counts[i] - 1].insert(desc_.level_sprout_bits[i]);
    }
    for (const auto& r : desc_.ctct_matmul_levels) graft_levels[r.level].insert(r.sprout_bits);
    for (const auto& r : desc_.conj_transpose_levels) graft_levels[r.level].insert(r.sprout_bits);
    if (desc_.prepared_level) graft_levels = {{*desc_.prepared_level, {cpu_params.getSproutBits(*desc_.prepared_level)}}};
    prepare_levels(0, std::move(graft_levels));
    for (const size_t level : desc_.bootstrap_output_levels) prepare_chain_view(level);
    GL_CUDA_CHECK(cudaDeviceSynchronize());
    impl_->preparing = false;
    // Every sprout key's shadow planes go up now, so the host keys can be freed.
    for (auto& [id, key] : impl_->main.sprout_keys) key->prepare(key->shadows.size());
    GL_CUDA_CHECK(cudaDeviceSynchronize());
    cpu_context_->keys = {};
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

void GLDeviceContext::prepare_levels(size_t first, std::map<size_t, std::set<size_t>> graft_levels) {
    const bool view = chain_output_level() != 0;
    const size_t top_sprout_bits = desc_.effective_top_sprout_bits();
    const auto prepared = [&](size_t level) { return !desc_.prepared_level || level == *desc_.prepared_level; };
    const auto prepare_rotation = [&](int64_t code, size_t level) {
        size_t cap = params().smallKeyLevel(code);
        if (desc_.application_rotation_levels) {
            const auto it = desc_.application_rotation_levels->find(code);
            if (it == desc_.application_rotation_levels->end()) return false;
            cap = std::min(cap, it->second);
        }
        return main_table_limb(level) <= cap;
    };
    const auto prepare_constants = [&](auto& data, const auto& units, const auto& drops,
                                      size_t sprout_bits, const std::vector<uint64_t>* p) {
        (void)rational_rescale_constants(*data.rational_rescale_cache, tables(), units, drops,
                                sprout_bits, 0, 0, 0, p);
        for (size_t k = 1; k <= drops.size(); ++k)
            for (size_t c = 0; c <= top_sprout_bits - sprout_bits; ++c)
                for (size_t b = 0; b <= (p && sprout_bits ? sprout_bits + c : 0); ++b)
                    (void)rational_rescale_constants(*data.rational_rescale_cache, tables(), units, drops,
                                            sprout_bits, k, c, b, p);
        seal_rational_rescale_constants(*data.rational_rescale_cache);
    };
    const auto own_p_driver = [&](size_t level, size_t extent, bool big, bool w_bsgs) {
        auto& driver = keyswitch_at(level, extent, 0, big, w_bsgs);
        prepare_constants(driver, driver.geometry.q_limbs, driver.prepared->drop_tables, 0, &driver.prepared->p_mod_q);
    };
    // A resident big bank supplies lower-level views instead of a full big key per level.
    size_t matmul_top = 0;
    if (desc_.matmul_relin_key_level && !view) {
        if (impl_->chain->ctct_matmul_keys.empty()) (void)ctct_matmul_key(*desc_.matmul_relin_key_level);
        for (size_t level = 0; level < impl_->chain->ctct_matmul_keys.size(); ++level)
            if (impl_->chain->ctct_matmul_keys[level]) matmul_top = level;
    }
    for (size_t level = first; level <= max_level(); ++level) {
        if (!prepared(level)) continue;
        if (params().small_relinearization_key && main_table_limb(level) <= params().smallKeyLevel(-2)) (void)relin_key(level);
        auto& rescale = rescale_tables_at(level);
        prepare_constants(rescale, rescale.q_limbs, rescale.drop_tables, 0, nullptr);
        auto& standard = keyswitch_at(level, n_);
        prepare_constants(standard, standard.geometry.q_limbs, standard.prepared->drop_tables, 0, &standard.prepared->p_mod_q);
        if (!desc_.relin_only) {
            (void)sigma_lut(SigmaOp::Conjugate, 0);
            if (params().small_conjugation_key && main_table_limb(level) <= params().smallKeyLevel(-1)) (void)op_key(SigmaOp::Conjugate, 0, level);
            for (int64_t step : view ? MyVector<int64_t>{} : desc_.x_rot) {
                if (!prepare_rotation((step % int64_t(n_) + n_) % n_, level)) continue;
                (void)sigma_lut(SigmaOp::RotateX, step);
                (void)op_key(SigmaOp::RotateX, step, level);
            }
            for (int64_t step : view ? MyVector<int64_t>{} : desc_.w_rot) {
                if (!prepare_rotation(n_ * ((step % int64_t(phi_) + phi_) % phi_), level)) continue;
                (void)sigma_lut(SigmaOp::RotateW, step);
                (void)op_key(SigmaOp::RotateW, step, level);
            }
        }
        for (size_t sprout_bits : graft_levels[level]) {
            gl_device_require(sprout_bits <= top_sprout_bits,
                "GLDeviceContext: polynomial key sprout_bits exceeds generated key support");
            if (!sprout_bits) continue;
            if (params().small_relinearization_key && main_table_limb(level) <= params().smallKeyLevel(-2)) (void)sprout_relin_key(level, sprout_bits);
            if (!desc_.relin_only) {
                if (params().small_conjugation_key && main_table_limb(level) <= params().smallKeyLevel(-1)) (void)sprout_op_key(SigmaOp::Conjugate, 0, level, sprout_bits);
                for (const auto op : {SigmaOp::RotateX, SigmaOp::RotateW})
                    for (int64_t step : op == SigmaOp::RotateX ? desc_.x_rot : desc_.w_rot)
                        if (prepare_rotation(op == SigmaOp::RotateX ? (step % int64_t(n_) + n_) % n_
                            : n_ * ((step % int64_t(phi_) + phi_) % phi_), level))
                            (void)sprout_op_key(op, step, level, sprout_bits);
            }
            auto& driver = keyswitch_at(level, n_, sprout_bits);
            prepare_constants(driver, driver.geometry.q_limbs, driver.prepared->drop_tables, sprout_bits, &driver.prepared->p_mod_q);
        }
        graft_levels[level].insert(0);
        for (size_t sprout_bits : graft_levels[level])
            for (size_t extent : {size_t{1}, size_t{2}, desc_.product_tile_extent, gl_device_keyswitch_tile(*this, level, sprout_bits)})
                (void)keyswitch_at(level, extent, sprout_bits);
        if (desc_.conjugate_transpose_key_level && main_table_limb(level) <= *desc_.conjugate_transpose_key_level) {
            (void)conj_transpose_key(level);
        }
        if (!desc_.relin_only) own_p_driver(level, n_, true, false);
        if (!view && desc_.matmul_relin_key_level && level <= matmul_top)
            (void)ctct_matmul_key(level);
    }
    if (!view && params().bts_keys && desc_.enable_w_rotation_keys && !desc_.prepared_level) {
        (void)dense_to_sparse_key();
        for (const size_t extent : {params().slice_x_p_count ? size_t{1} : size_t{0}, kDenseToSparseTile}) {
            if (!extent) continue;
            auto& driver = dense_to_sparse_keyswitch_at(extent);
            prepare_constants(driver, driver.geometry.q_limbs, driver.prepared->drop_tables, 0, &driver.prepared->p_mod_q);
        }
    }
    if (!desc_.relin_only && desc_.enable_w_rotation_keys && desc_.prepared_level) {
        const size_t level = *desc_.prepared_level;
        for (size_t step = desc_.bootstrap_w_bsgs_baby_step_count; step < phi();
             step += desc_.bootstrap_w_bsgs_baby_step_count) {
            (void)sigma_lut(SigmaOp::RotateW, step);
            (void)op_key(SigmaOp::RotateW, step, level);
        }
        for (const size_t extent : {size_t{1}, n_}) own_p_driver(level, extent, false, true);
    } else if (!desc_.relin_only && desc_.enable_w_rotation_keys && desc_.bootstrap_mult_levels) {
        const auto& bootstrap = gl_device_bootstrap_material(*this);
        if (!view) {
            for (size_t extent = 1; extent <= n_; extent *= 2)
                if (extent == 1 || extent == bootstrap.stc.y_extent ||
                    extent == std::min(n_, 2 * bootstrap.stc.y_extent))
                    own_p_driver(bootstrap.stc.level, extent, false, true);
        }
        const auto& cts = bootstrap.cts;
        (void)bootstrap_transpose_key(true); (void)bootstrap_transpose_driver(true);
        if (!view) (void)bootstrap_transpose_key(false), (void)bootstrap_transpose_driver(false);
        own_p_driver(cts.level, 1, false, true);
        for (size_t step = desc_.bootstrap_w_bsgs_baby_step_count;
             step < phi(); step += desc_.bootstrap_w_bsgs_baby_step_count) {
            (void)sigma_lut(SigmaOp::RotateW, step);
            (void)op_key(SigmaOp::RotateW, step, cts.level);
        }
        for (const size_t extent : {cts.y_extent, std::min(n_, 2 * cts.y_extent)})
            own_p_driver(cts.level, extent, false, true);
        (void)graph_scratch(gl_device_mod1_tile_workspace_bytes(*this,
            bootstrap.mod1_plan.physical_level_by_logical.at(bootstrap.layout.mod1_input_level), bootstrap.mod1_plan));
    }
    for (auto& [key, cache] : impl_->chain->rational_rescale_caches) seal_rational_rescale_constants(*cache);
    for (auto& [level, tables] : impl_->chain->rescale_tables)
        seal_rational_rescale_constants(*tables->rational_rescale_cache);
}

// The main chain's primes through `output_level` and the next, then the bootstrap's.
void GLDeviceContext::prepare_chain_view(size_t output_level) {
    const GLBootstrapLayout layout = gl_device_bts16_layout_of(desc_);
    const size_t top = layout.circuit_output_level;
    const auto& counts = layout.level_q_counts;
    gl_device_require(output_level > layout.stc_input_level && output_level < top &&
        std::find(counts.begin(), counts.end(), output_level + 1) != counts.end(),
        "GLDeviceContext: a bootstrap output level must be an application level below the circuit output");
    if (impl_->views.count(output_level)) return;
    auto view = std::make_unique<GLChain>();
    view->output_level = output_level;
    view->skipped = top - output_level - 1;
    for (uint32_t limb = 0; limb < impl_->main.q_moduli.size(); ++limb)
        if (limb <= output_level + 1 || limb > top) {
            view->main_limbs.push_back(limb);
            view->q_moduli.push_back(impl_->main.q_moduli[limb]);
        }
    view->tables = make_chain_tables(view->main_limbs);
    const size_t skipped = view->skipped;
    impl_->views.emplace(output_level, std::move(view));
    GLChainScope scope(*this, output_level);
    for (const auto& r : desc_.conj_transpose_levels)
        if (r.level > top) gl_device_prepare_conjugate_transpose(*this, r.level - skipped, r.sprout_bits);
    std::map<size_t, std::set<size_t>> graft_levels;
    for (size_t i = 0; i < counts.size(); ++i)
        if (counts[i] - 1 > top) graft_levels[counts[i] - 1 - skipped].insert(layout.level_sprout_bits[i]);
    prepare_levels(output_level, std::move(graft_levels));
}

size_t GLDeviceContext::transient_budget() const { return impl_->transient_budget; }

// Device buffers free in stream order; one sync covers work queued by other host threads.
GLDeviceContext::~GLDeviceContext() { (void)cudaDeviceSynchronize(); }

void GLDeviceContext::require_preparing(const char* resource) const {
    if (!impl_->preparing)
        throw std::runtime_error(std::string("cuda_gl: ") + resource +
            " is not resident; resources must be prepared during GPU context construction");
}

std::vector<std::pair<std::string, size_t>> GLDeviceContext::key_bytes_by_kind() const {
    const auto bytes = [](const auto& key) -> size_t { return key ? key->device_bytes() : 0; };
    const auto sum = [&](const auto& keys) {
        size_t total = 0;
        for (const auto& key : keys) total += bytes(key);
        return total;
    };
    const auto sum_values = [&](const auto& map, int family = -1) {
        size_t total = 0;
        for (const auto& [k, key] : map)
            if (family < 0 || std::get<0>(k) == family) total += bytes(key);
        return total;
    };
    return {{"relinearization", sum(impl_->chain->relin_keys)},
            {"conjugation", sum_values(impl_->chain->op_keys, static_cast<int>(SigmaOp::Conjugate))},
            {"X rotations", sum_values(impl_->chain->op_keys, static_cast<int>(SigmaOp::RotateX))},
            {"W rotations", sum_values(impl_->chain->op_keys, static_cast<int>(SigmaOp::RotateW))},
            {"conjugate transpose", sum(impl_->chain->conj_transpose_keys)},
            {"CtS AKS", bytes(impl_->chain->bootstrap_transpose_keys[1])},
            {"StC GHS", bytes(impl_->chain->bootstrap_transpose_keys[0])},
            {"ccmm", sum(impl_->chain->ctct_matmul_keys)},
            {"W BSGS", bytes(impl_->w_rotation_keys)},
            {"dense to sparse", bytes(impl_->dense_to_sparse_key)},
            {"sprout", sum_values(impl_->chain->sprout_keys)}};
}

void gl_device_compact_to_active_storage(GLDeviceCiphertext& ct) {
    gl_device_require(ct.side_limb_count == 0,
        "cuda_gl compact-to-active: consume ModRaise side limbs first");
    const size_t limbs = ct.limb_count();
    const size_t tail = ct.shadow_slots;
    gl_device_require<std::logic_error>(!(ct.sprout_limb_count > tail),
        "cuda_gl compact-to-active: live sprout exceeds sprout storage");
    for (auto& component : ct.comps) {
        gl_device_require<std::logic_error>(component != nullptr && !(component->limb_count() < limbs),
            "cuda_gl compact-to-active: component is shorter than its level");
        const size_t component_tail =
            component->limb_count() >= limbs + tail ? tail : 0;
        if (component->limb_count() > limbs + component_tail) {
            component->compact_keeping_tail(limbs, component_tail);
        }
    }
    if (tail != 0) ct.shadow_base_slot = limbs;
}

void gl_device_release_detached_sprout_storage(GLDeviceCiphertext& ct) {
    gl_device_require(ct.sprout_bits == 0 && ct.sprout_limb_count == 0 && ct.side_limb_count == 0,
        "cuda_gl sprout release requires a detached ciphertext");
    if (ct.shadow_slots == 0) {
        gl_device_compact_to_active_storage(ct);
        return;
    }
    const size_t limbs = ct.limb_count();
    for (auto& component : ct.comps) {
        gl_device_require<std::logic_error>(component != nullptr && !(component->limb_count() < limbs),
            "cuda_gl sprout release found a short component");
        component->compact_keeping_tail(limbs, /*tail_limbs=*/0);
    }
    ct.shadow_slots = 0;
    ct.shadow_base_slot = 0;
}

void gl_device_ensure_sprout_storage(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& ct) {
    const size_t limbs = ct.limb_count();
    if (ct.shadow_slots != 0) {
        gl_device_require<std::logic_error>(!(ct.shadow_slots < ct.sprout_limb_count),
            "cuda_gl sprout metadata does not match its storage");
        for (const auto& component : ct.comps) {
            gl_device_require<std::logic_error>(component != nullptr &&
                !(component->limb_count() < limbs + ct.shadow_slots),
                "cuda_gl sprout component is too short");
        }
        return;
    }
    const size_t shadows = ctx.shadow_count();
    gl_device_require(ct.sprout_bits == 0 && ct.sprout_limb_count == 0 &&
        ct.side_limb_count == 0 && !ct.comps.empty() && shadows != 0,
        "cuda_gl cannot attach sprouts to this ciphertext shape");
    const size_t y_extent = ct.comps.front()->y_extent();
    for (const auto& component : ct.comps)
        gl_device_require<std::logic_error>(component && component->y_extent() == y_extent &&
            component->limb_count() >= limbs, "cuda_gl sprout component geometry mismatch");
    for (auto& component : ct.comps) {
        component->compact_keeping_tail(limbs, /*tail_limbs=*/0);
        component->append_limb_count(limbs + shadows);
    }
    ct.shadow_base_slot = limbs;
    ct.shadow_slots = shadows;
}

size_t GLDeviceContext::shadow_count() const {
    return cpu_context_->params.getShadowModuli().size();
}

namespace {

MyVector<uint64_t> host_moduli(const GLDeviceContext& ctx, size_t units, size_t shadows) {
    const auto& q = ctx.q_moduli();
    const auto& shadow_moduli = ctx.host().params.getShadowModuli();
    MyVector<uint64_t> result(q.begin(), q.begin() + units);
    result.insert(result.end(), shadow_moduli.begin(), shadow_moduli.begin() + shadows);
    return result;
}

size_t validate_download(const GLDeviceContext& ctx, const GLDeviceCiphertext& ct) {
    gl_device_require(ct.comp_count() >= 2 && ct.comps.front() != nullptr,
        "ciphertext download needs at least two components");
    const size_t extent = ct.comps.front()->y_extent();
    gl_device_require(ct.limb_count() != 0 && ct.limb_count() <= ctx.q_moduli().size() &&
        ct.sprout_limb_count <= ctx.shadow_count() && ct.sprout_limb_count <= ct.shadow_slots,
        "ciphertext download: invalid level");
    for (const auto& comp : ct.comps)
        gl_device_require(comp && comp->n() == ctx.n() && comp->phi() == ctx.phi() &&
            comp->y_extent() == extent && comp->limb_count() >= ct.limb_count() + ct.shadow_slots,
            "ciphertext download: invalid component geometry");
    return extent;
}

MyVector<MyVector<GLPoly3D>> host_components(
    size_t components, size_t slots, size_t n, size_t phi) {
    std::vector<std::unique_ptr<GLPoly3D>> owned(components * slots);
#pragma omp parallel for schedule(static) if (owned.size() > 1)
    for (size_t index = 0; index < owned.size(); ++index)
        owned[index] = std::make_unique<GLPoly3D>(n, phi, false);
    MyVector<MyVector<GLPoly3D>> polys(components);
    for (size_t component = 0; component < components; ++component) {
        polys[component].reserve(slots);
        for (size_t slot = 0; slot < slots; ++slot)
            polys[component].emplace_back(std::move(*owned[component * slots + slot]));
    }
    return polys;
}

}  // namespace

GLHostSliceCiphertext GLDeviceContext::download_y_slice(const GLDeviceCiphertext& ct) {
    validate_download(*this, ct);
    gl_device_require(ct.state_known,
        "GLDeviceContext::download_y_slice: need a state-known two-component ciphertext");
    gl_device_require(!(gl_domain_has_y_eval(ct.domain)),
        "GLDeviceContext::download_y_slice: cannot extract a coefficient-Y slice from an EvalY domain");
    const size_t units = ct.limb_count();
    const size_t shadows = ct.sprout_limb_count;
    const size_t slots = units + shadows;

    GLHostSliceCiphertext out{.polys = MyVector<MyVector<GLSplitPoly2D>>(ct.comp_count()),
        .moduli = host_moduli(*this, units, shadows), .scale = ct.scale,
        .domain = ct.domain,
        .message_encoding_state = {false, ct.message_state.x_eval, ct.message_state.w_eval}, .q_limb_count = units,
        .shadow_limb_count = shadows, .sprout_bits = ct.sprout_bits, .exact_scale = ct.exact_scale};
    for (auto& component : out.polys) {
        component.reserve(slots);
        for (size_t slot = 0; slot < slots; ++slot) component.emplace_back(n_, phi());
    }

    std::vector<GLYSliceDownload> jobs;
    jobs.reserve(ct.comp_count() * slots * GLDevicePoly3D::kPartCount);
    for_each_ciphertext_plane(ct, units, shadows,
        [&](size_t component, GLCiphertextPlaneKind kind, size_t index,
            size_t part, const int32_t* source) {
            const bool shadow = kind == GLCiphertextPlaneKind::Shadow;
            auto& poly = out.polys[component][shadow ? units + index : index];
            jobs.push_back({source, part == 0 ? &poly.u : &poly.v,
                tables().host_mont(shadow ? shadow_table_base() + index : index)});
        });
    gl_device_download_y_slices_u32(jobs);
    return out;
}

MyVector<Matrix> GLDeviceContext::decrypt(const GLDeviceCiphertext& ct) {
    gl_device_require(ct.comp_count() == 2,
        "GLDeviceContext::decrypt: expected a 2-component ciphertext (relinearize first)");
    const size_t units = ct.limb_count();
    const size_t shadows = ct.sprout_limb_count;
    gl_device_require(validate_download(*this, ct) == n_,
        "GLDeviceContext::decrypt: expected full ciphertext geometry");
    auto components = host_components(
        ct.comp_count(), units + shadows, n_, phi());
    std::vector<GLPlaneDownload> jobs;
    jobs.reserve(ct.comp_count() * (units + shadows) * GLDevicePoly3D::kPartCount);
    for_each_ciphertext_plane(ct, units, shadows,
        [&](size_t component, GLCiphertextPlaneKind kind, size_t index,
            size_t part, const int32_t* source) {
            const bool shadow = kind == GLCiphertextPlaneKind::Shadow;
            jobs.push_back({source,
                &components[component][shadow ? units + index : index], part,
                tables().host_mont(shadow ? shadow_table_base() + index : index)});
        });
    gl_device_download_planes_u32(jobs);
    return gl_decrypt(*cpu_context_, components, units, shadows,
        ct.exact_scale.configured ? ct.exact_scale.value() : ct.scale,
        ct.state_known ? ct.domain : GLDomain::EvalXYW,
        ct.state_known ? ct.message_state : GLMessageEncodingState::xyw(),
        ct.sprout_bits);
}

}  // namespace cuda_gl
