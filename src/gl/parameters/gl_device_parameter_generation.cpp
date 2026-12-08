#include "gl_device_parameter_generation.hpp"
#include "util/throw_if.hpp"

#include "gl/backend/cuda/runtime/gl_device_require.hpp"
#include "math/modarith.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {

constexpr size_t kGlPlannerMaxShadows = 3;
constexpr long double kGlSproutStaticProductSegmentBits = 29.0L;

// The shadows' CRT range covers one worst-shape graft product of the top sprout.
bool shadows_cover(const std::vector<uint64_t>& shadows, size_t top_sprout_bits) {
    return gl_sprout_capacity_is_safe(2.0L * top_sprout_bits + kGlSproutStaticProductSegmentBits, gl_shadow_capacity_bits(shadows));
}

// The ring's transform primes (1 mod lcm(4np, Rader length)) in the GPU band, ascending; cached per ring.
std::vector<uint64_t> gl_unit_menu(size_t n, size_t p) {
    static std::mutex mutex;
    static std::map<std::pair<size_t, size_t>, std::vector<uint64_t>> menus;
    std::lock_guard lock(mutex);
    const auto [it, fresh] = menus.try_emplace({n, p});
    const uint64_t step = fast_rader_prime_modulus_factor(n, p);
    for (uint64_t q = (kGlDevicePrimeLowExclusive / step + 1) * step + 1; fresh && q <= kGlDevicePrimeHighInclusive; q += step)
        if (is_prime_u32(static_cast<uint32_t>(q))) it->second.push_back(q);
    return it->second;
}

struct ChainStageSpec {
    size_t target_bits = 0, max_drops = cuda_gl::kGlDeviceMaxDrops;
    std::optional<size_t> max_upper_sprout_bits;  // unset: the top sprout
};

struct ChainPlan {
    std::vector<uint64_t> q_moduli;
    std::vector<size_t> q_counts;
    std::vector<uint8_t> sprout_bits_list;
};

// The Q chain bottom-up from a sprout-free start, q0 first. A dynamic program over (stage, sprout) picks every stage's
// prime count (the fewest the band reaches, up to its max_drops) and upper sprout (fewest primes, least live-Q area, smallest sprouts); each stage then takes the
// unused primes whose total width is nearest its target, carrying the boundary error.
ChainPlan plan_cumulative_chain(size_t n, size_t p, const std::vector<ChainStageSpec>& stages, size_t top,
                                uint64_t floor) {
    throw_if(stages.empty() || top > kGlMaxSproutBits, "gl_chain_planner: invalid geometry");
    std::vector<uint64_t> menu = gl_unit_menu(n, p);
    std::erase_if(menu, [&](uint64_t q) { return q <= floor; });
    throw_if(menu.size() < 8, "gl_chain_planner: prime menu is too short");
    std::vector<double> lg(menu.size());
    for (size_t i = 0; i < menu.size(); ++i) lg[i] = std::log2(static_cast<double>(menu[i]));
    // A block of d primes reaches [d lo, d hi], up to the drift; near either end its error has one sign only.
    const auto reachable = [&](size_t d, double width) { return width >= d * lg.front() - 0.3 && width <= d * lg.back() + 0.3; };
    const auto edge = [&](size_t d, double width) { return size_t{width < d * lg.front() + 0.5 || width > d * lg.back() - 0.5}; };

    using Cost = std::tuple<size_t, size_t, size_t, size_t>;  // drops, edge widths, live-Q area, sprout sum
    const size_t S = stages.size();
    std::vector<std::vector<Cost>> cost(S + 1, std::vector<Cost>(top + 1, {SIZE_MAX, 0, 0, 0}));
    std::vector<std::vector<std::pair<size_t, size_t>>> from(S + 1, std::vector<std::pair<size_t, size_t>>(top + 1));
    cost[0][0] = {0, 0, 0, 0};
    for (size_t i = 0; i < S; ++i)
        for (size_t lower = 0; lower <= top; ++lower) {
            if (std::get<0>(cost[i][lower]) == SIZE_MAX) continue;
            const ChainStageSpec& st = stages[i];
            for (size_t upper = 0; upper <= std::min(top, st.max_upper_sprout_bits.value_or(top)); ++upper)
                for (size_t d = 1; d <= st.max_drops; ++d)
                    if (const double width = double(st.target_bits) - double(upper) + double(lower); reachable(d, width)) {
                        const auto [drops, edges, area, sprouts] = cost[i][lower];
                        const Cost next{drops + d, edges + edge(d, width), area + d * (S - i), sprouts + upper};
                        if (next < cost[i + 1][upper]) cost[i + 1][upper] = next, from[i + 1][upper] = {lower, d};
                        break;
                    }
        }
    for (size_t i = 1; i <= S; ++i)
        if (std::ranges::all_of(cost[i], [](const Cost& c) { return std::get<0>(c) == SIZE_MAX; }))
            throw std::invalid_argument("gl_chain_planner: stage " + std::to_string(i - 1) + " (" +
                                        std::to_string(stages[i - 1].target_bits) + " bits) fits no " + std::to_string(stages[i - 1].max_drops) + " or fewer primes of " +
                                        std::to_string(lg.front()).substr(0, 5) + " to " + std::to_string(lg.back()).substr(0, 5) +
                                        " bits with sprouts of at most " + std::to_string(top) + " bits");
    const auto best = std::min_element(cost[S].begin(), cost[S].end());
    std::vector<size_t> sprout(S + 1), drops(S + 1);
    sprout[S] = static_cast<size_t>(best - cost[S].begin());
    for (size_t i = S; i > 0; --i) std::tie(sprout[i - 1], drops[i]) = from[i][sprout[i]];

    // The unused primes nearest a width: a scan for one, two pointers for two, and a fixed first prime for three.
    std::vector<bool> used(menu.size());
    const auto nearest = [&](double target, size_t d) {
        std::vector<size_t> free, block;
        for (size_t k = 0; k < menu.size(); ++k)
            if (!used[k]) free.push_back(k);
        double gap = INFINITY;
        const auto pairs = [&](size_t first, double t, std::vector<size_t> prefix) {
            for (size_t a = first, b = free.size() - 1; a < b;) {
                const double sum = lg[free[a]] + lg[free[b]];
                if (std::abs(sum - t) < gap) gap = std::abs(sum - t), block = prefix, block.push_back(free[a]), block.push_back(free[b]);
                sum < t ? ++a : --b;
            }
        };
        if (d == 1)
            for (const size_t k : free)
                if (std::abs(lg[k] - target) < gap) gap = std::abs(lg[k] - target), block = {k};
        if (d == 2) pairs(0, target, {});
        if (d == 3)
            for (size_t a = 0; a + 2 < free.size(); ++a) pairs(a + 1, target - lg[free[a]], {free[a]});
        return block;
    };
    ChainPlan plan;
    double error = 0;
    for (size_t i = 1; i <= S; ++i) {
        const double width = double(stages[i - 1].target_bits) - double(sprout[i]) + double(sprout[i - 1]);
        std::vector<size_t> block = nearest(width - error, drops[i]);
        std::sort(block.rbegin(), block.rend());
        for (const size_t k : block) used[k] = true, plan.q_moduli.push_back(menu[k]), error += lg[k];
        error -= width;
        if (std::abs(error) > 0.5)
            throw std::invalid_argument("gl_chain_planner: stage " + std::to_string(i - 1) + " misses its width by " +
                                        std::to_string(error) + " bits (too few unused primes near it)");
        plan.q_counts.push_back(plan.q_moduli.size());
        plan.sprout_bits_list.push_back(static_cast<uint8_t>(sprout[i]));
    }
    return plan;
}


std::vector<uint8_t> expand_sprout_bits_by_q_prefix(const ChainPlan& plan) {
    std::vector<uint8_t> result(plan.q_moduli.size(), plan.sprout_bits_list.front());
    for (size_t stage = 0; stage + 1 < plan.q_counts.size(); ++stage) {
        const size_t begin = plan.q_counts[stage];
        const size_t end = plan.q_counts[stage + 1];
        std::fill(result.begin() + begin, result.begin() + end, plan.sprout_bits_list[stage + 1]);
        result[begin - 1] = plan.sprout_bits_list[stage];
    }
    return result;
}

long double widest_gadget_digit_bits(const std::vector<uint64_t>& q_moduli, size_t dnum, bool graft,
                                     const std::vector<uint8_t>& sprout_bits_list, const std::vector<uint32_t>& cuts) {
    throw_if(q_moduli.empty() || dnum == 0 || dnum > q_moduli.size(), "raw BConv P bound: invalid Q/dnum geometry");
    long double widest = 0.0L;
    for (size_t active = 1; active <= q_moduli.size(); ++active)
        widest = std::max(widest, gl_widest_gadget_digit_bits(q_moduli, active, dnum, graft,
                                                              graft && active <= sprout_bits_list.size() ? sprout_bits_list[active - 1] : 0, cuts));
    return widest;
}

// Minimax partition of Q into dnum contiguous digits by bits.
std::vector<uint32_t> balanced_gadget_cuts(const std::vector<uint64_t>& q, size_t dnum, size_t sprout_cap_bits) {
    const size_t m = q.size(), parts = std::min(dnum, m);
    std::vector<double> prefix(m + 1, 0.0);
    for (size_t i = 0; i < m; ++i)
        prefix[i + 1] = (i ? prefix[i] : static_cast<double>(sprout_cap_bits)) + std::log2(static_cast<double>(q[i]));
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> best(parts + 1, std::vector<double>(m + 1, inf));
    std::vector<std::vector<size_t>> from(parts + 1, std::vector<size_t>(m + 1, 0));
    best[0][0] = 0.0;
    for (size_t j = 1; j <= parts; ++j)
        for (size_t i = j; i <= m; ++i)
            for (size_t c = j - 1; c < i; ++c) {
                const double widest = std::max(best[j - 1][c], prefix[i] - prefix[c]);
                if (widest < best[j][i]) best[j][i] = widest, from[j][i] = c;
            }
    std::vector<uint32_t> cuts(parts + 1, static_cast<uint32_t>(m));
    for (size_t j = parts, i = m; j > 0; --j) cuts[j - 1] = static_cast<uint32_t>(i = from[j][i]);
    return cuts;
}

// log2(dnum sigma) bits over the widest digit, plus log2(sqrt n) for big keyswitches.
double gl_default_p_headroom_bits(size_t dnum, size_t n, bool big_keyswitch) {
    return std::ceil(std::log2(static_cast<double>(dnum) * kGlErrorStddev)) +
           (big_keyswitch ? std::ceil(0.5 * std::log2(static_cast<double>(n))) : 0.0);
}

void plan_p_and_shadows(GLParamsConfig& desc, double headroom) {
    const auto& q = desc.explicit_q_moduli;
    const size_t top = desc.graft.top_sprout_bits, dnum = desc.ks_dnum;
    const bool graft = desc.graft.enabled;
    std::vector<uint64_t> menu = gl_unit_menu(desc.n, desc.p);
    std::erase_if(menu, [&](uint64_t m) { return std::ranges::find(q, m) != q.end(); });
    std::ranges::reverse(menu);
    throw_if(menu.size() < 3, "reduction-free raw-BConv planner: prime menu is too short");
    size_t shadows = 0;
    if (graft) {
        for (shadows = 2; shadows <= kGlPlannerMaxShadows && !shadows_cover({menu.begin(), menu.begin() + shadows}, top);)
            ++shadows;
        throw_if(shadows > kGlPlannerMaxShadows, "reduction-free raw-BConv planner: no shadow count meets sprout capacity");
    }
    desc.graft.shadow_moduli.assign(menu.begin(), menu.begin() + shadows);
    menu.erase(menu.begin(), menu.begin() + shadows);
    const auto p_primes = [&](const std::vector<uint32_t>& cuts) {
        const long double required = widest_gadget_digit_bits(q, dnum, graft, desc.graft.sprout_bits_by_level, cuts) + headroom;
        size_t count = 0;
        for (long double available = 0.0L; available + 1.0e-12L < required; ++count) {
            if (count == menu.size()) return menu.size() + 1;
            available += std::log2(static_cast<long double>(menu[count]));
        }
        return count;
    };
    const std::vector<uint32_t> balanced = balanced_gadget_cuts(q, dnum, top);
    if (p_primes(balanced) < p_primes({})) desc.gadget_q_cuts = balanced;
    const size_t p_count = p_primes(desc.gadget_q_cuts);
    throw_if(p_count > menu.size(), "reduction-free raw-BConv planner: P menu cannot cover the widest gadget digit");
    desc.explicit_p_moduli.assign(menu.begin(), menu.begin() + static_cast<std::ptrdiff_t>(p_count));
}

// The request's stages bottom-up (bootstrap: StC, the application levels, Mod1 and CtS, every bootstrap boundary
// sprout-free; leveled: the application levels, and one more for a grafted big switch), the Q chain and its P and
// shadow bases.
GLParamsConfig plan_chain(const GLParamsRequest& request) {
    const GLBootstrapShape& shape = request.bootstrap_shape;
    const size_t scale = request.log_scale, depth = request.mult_depth;
    throw_if(!gl_device_ring_supported(request.n, request.p), "gl_cuda_params: the CUDA backend has no transforms for this ring");
    throw_if(scale >= shape.q0_bits || depth == 0, "gl_cuda_params: the scale must be below q0 and the depth positive");
    throw_if(request.bootstrap && shape.mod1_bits >= 62, "gl_cuda_params: Mod1 levels stay below 62 bits (their rescale divides in 64-bit integers)");
    const size_t top = scale >= 29 && scale <= 31 ? 0 : 28;
    const bool big = request.bootstrap || !request.requirements.conj_transposes.empty() || !request.requirements.ccmm.empty();
    // The bootstrap's q0 (the dense-to-sparse and ModRaise modulus) stays sprout-free.
    const ChainStageSpec application{scale, top && scale >= 56 ? 3u : 2u};
    std::vector<ChainStageSpec> stages{{shape.q0_bits, 2, request.bootstrap ? 0 : top}};
    if (request.bootstrap) {
        stages.push_back({shape.stc_bits, 2, 0});
        stages.insert(stages.end(), depth, application);
        stages.back().max_upper_sprout_bits = 0;
        stages.insert(stages.end(), shape.mod1_depth(), {shape.mod1_bits, 2, 0});
        stages.push_back({shape.cts_bits, 2, 0});
    } else {
        stages.insert(stages.end(), depth + (big && top ? 1 : 0), application);
    }
    // Primes above 2^28 first; smaller ones only for a chain those cannot plan.
    const ChainPlan plan = [&] {
        try {
            return plan_cumulative_chain(request.n, request.p, stages, top, uint64_t{1} << 28);
        } catch (const std::invalid_argument&) {
            return plan_cumulative_chain(request.n, request.p, stages, top, 0);
        }
    }();
    GLParamsConfig c;
    c.n = request.n, c.p = request.p, c.phi = request.p - 1, c.ks_dnum = std::min(shape.gadget_digits, plan.q_moduli.size()), c.bootstrap_shape = shape;
    c.dense_secret_key_hamming_weight = shape.dense_hamming_weight;
    c.log_scale = static_cast<double>(scale), c.scale = std::ldexp(1.0L, static_cast<int>(scale));
    c.explicit_q_moduli = plan.q_moduli;
    c.graft = {.enabled = top != 0, .sprout_bits_by_level = expand_sprout_bits_by_q_prefix(plan),
               .top_sprout_bits = static_cast<uint8_t>(top)};
    const size_t levels = request.bootstrap ? plan.q_counts.size() : depth + 1;
    c.level_q_counts.assign(plan.q_counts.begin(), plan.q_counts.begin() + levels);
    c.level_sprout_bits.assign(plan.sprout_bits_list.begin(), plan.sprout_bits_list.begin() + levels);
    if (request.bootstrap) {
        c.bootstrap_mult_levels = depth, c.enable_w_rotation_keys = true;
        c.bootstrap_w_bsgs_baby_step_count = shape.w_bsgs_babies ? shape.w_bsgs_babies : gl_device_w_bsgs_baby(c.phi);
        c.d2s_q_units = plan.q_counts.front();
    }
    plan_p_and_shadows(c, request.p_headroom_bits.value_or(gl_default_p_headroom_bits(c.ks_dnum, c.n, big)));
    gl_plan_keyswitch_p(c, request.p_headroom_bits.value_or(gl_default_p_headroom_bits(c.ks_dnum, c.n, big)));
    return c;
}

}  // namespace

GLParamsConfig gl_cuda_params(const GLParamsRequest& request) {
    const GLRequirements& req = request.requirements;
    GLParamsConfig c = plan_chain(request);
    const int64_t n = static_cast<int64_t>(c.n), phi = static_cast<int64_t>(c.phi);
    const size_t floor = request.bootstrap ? 1 : 0, depth = request.mult_depth, limbs = c.explicit_q_moduli.size();
    const auto& counts = c.level_q_counts;
    const auto& sprouts = c.level_sprout_bits;
    const auto physical = [&](size_t l) {
        throw_if(l > depth, "gl_cuda_params: a key level exceeds the application top");
        return counts.at(l + floor) - 1;
    };
    // Keys default to the application top (a bench's prepared level).
    const size_t app = request.prepared_level.value_or(physical(depth));
    const auto level_of = [&](std::optional<size_t> l) { return l ? physical(*l) : app; };
    for (const auto& mm : req.ccmm) {
        throw_if(mm.input == 0 || mm.output + 1 != mm.input, "gl_cuda_params: a CCMM drops exactly one logical level");
        c.ctct_matmul_levels.push_back({physical(mm.input), sprouts.at(mm.input + floor)});
    }
    for (const size_t l : req.conj_transposes) c.conj_transpose_levels.push_back({physical(l), sprouts.at(l + floor)});
    const bool boot = request.bootstrap && !request.prepared_level;
    if (boot) {
        // CtS AKS key error <= 2^mod1 / k (sqrt 2 / 4: the X rows' L1) 8 n^2 N 39 / P < 1/2: the leading P primes beating it.
        const double needed = double(c.bootstrap_shape.mod1_bits) - std::log2(c.bootstrap_shape.mod1_k) - 1.5 +
                              std::log2(8.0 * double(n * n) * double(2 * n * phi) * 39.0);
        double have = 0.0;
        for (c.cts_aks_p_count = 0; have <= needed && c.cts_aks_p_count < c.explicit_p_moduli.size();)
            have += std::log2(double(c.explicit_p_moduli[c.cts_aks_p_count++]));
        throw_if(have <= needed, "gl_cuda_params: P cannot carry the CtS AKS key's error bound");
        c.slice_x_p_count = req.slice_bootstrap ? 2 : 0;
        c.stc_transpose_q_count = counts.at(1), c.stc_transpose_p_count = 5;
    }
    for (const size_t level : req.bootstrap_levels) {
        throw_if(!request.bootstrap || level == 0 || level > depth, "gl_cuda_params: a bootstrap level lies outside [1, the application top]");
        if (level < depth && std::ranges::find(c.bootstrap_output_levels, physical(level)) == c.bootstrap_output_levels.end())
            c.bootstrap_output_levels.push_back(physical(level));
    }
    // A landing view projects its keys from Mod1's input and above, where it switches over all of P.
    if (!c.bootstrap_output_levels.empty())
        for (size_t l = counts[counts.size() - 2] - 1; l < c.keyswitch_p_counts.size(); ++l)
            c.keyswitch_p_counts[l] = c.explicit_p_moduli.size();
    // A big key covers each level it serves, one prime higher where a grafted switch borrows it.
    for (const bool matmul : {false, true})
        for (const auto& b : matmul ? c.ctct_matmul_levels : c.conj_transpose_levels) {
            const size_t working = b.level + (b.sprout_bits ? 1 : 0);
            throw_if(working >= limbs, "gl_cuda_params: a grafted big switch has no Q prime above its level");
            c.conjugate_transpose_key_level = std::max(c.conjugate_transpose_key_level.value_or(0), working);
            if (matmul) c.matmul_relin_key_level = std::max(c.matmul_relin_key_level.value_or(0), working);
        }

    // Small keys at the highest level each runs (codes: -2 relinearization, -1 conjugation, otherwise x + n * w).
    auto& caps = c.small_key_levels;
    const auto key = [&](int64_t code, size_t level) { if (code) caps[code] = std::max(caps[code], level); };
    const auto norm = [](int64_t k, int64_t m) { return (k % m + m) % m; };
    const auto add = [](MyVector<int64_t>& steps, int64_t step) {
        if (step && std::ranges::find(steps, step) == steps.end()) steps.push_back(step);
    };
    key(-2, level_of(req.relinearization_level));
    key(-1, level_of(req.conjugation_level));
    for (const int64_t x : req.x_rotations) {
        key(norm(x, n), req.x_rotation_levels.contains(x) ? physical(req.x_rotation_levels.at(x)) : app);
        add(c.x_rot, norm(x, n));
    }
    for (const int64_t w : req.w_rotations) {
        key(n * norm(w, phi), req.w_rotation_levels.contains(w) ? physical(req.w_rotation_levels.at(w)) : app);
        add(c.w_rot, norm(w, phi));
    }
    c.application_rotation_levels.emplace();
    for (const auto& [code, level] : caps)
        if (code > 0) c.application_rotation_levels->emplace(code, level);
    c.public_key = req.public_key, c.prepared_level = request.prepared_level;
    c.product_tile_extent = request.product_tile_extent;
    c.relin_only = request.prepared_level || (!req.conjugation && c.x_rot.empty() && c.w_rot.empty() &&
                                              req.conj_transposes.empty() && req.ccmm.empty() && !request.bootstrap);
    c.small_relinearization_key = req.relinearization || boot;
    c.small_conjugation_key = !c.relin_only && (req.conjugation || boot);
    caps.try_emplace(-2, app), caps.try_emplace(-1, app);
    if (boot) {  // Mod1's products and conjugations
        const size_t mod1 = counts[counts.size() - 2] - 1;
        key(-2, mod1), key(-1, mod1);
    }
    if (c.relin_only) c.x_rot.clear(), c.w_rot.clear();
    c.bts_keys = boot;
    if (c.enable_w_rotation_keys && !c.relin_only) {  // the W BSGS bank
        const size_t b = c.bootstrap_w_bsgs_baby_step_count;
        throw_if(b == 0 || b > c.phi, "gl_cuda_params: the W BSGS baby count must be in [1, phi]");
        for (size_t w = 1; w < c.phi; w += w < b ? 1 : b) key(n * int64_t(w), boot ? limbs - 1 : app);
    }
    // A kernel base conversion reads at most kGlDeviceMaxP rows: ModDown's P, a row per dropped prime and a shrink
    // row; ModUp's digit and its sprout row.
    size_t widest = 0;
    for (const auto& digit : gl_hybrid_gadget_digits(limbs, limbs, c.ks_dnum, c.graft.enabled, c.gadget_q_cuts))
        widest = std::max(widest, digit.size() + (c.graft.enabled ? 1 : 0));
    const size_t pc = c.explicit_p_moduli.size();
    throw_if(c.ks_dnum > cuda_gl::kGlDeviceMaxDigits || pc + cuda_gl::kGlDeviceMaxDrops + 1 > cuda_gl::kGlDeviceMaxP ||
                 widest > cuda_gl::kGlDeviceMaxP || limbs + pc + c.graft.shadow_moduli.size() > cuda_gl::kGlDeviceMaxQp,
             "gl_cuda_params: the keyswitch kernels take at most 6 gadget digits, 29 P primes, 32 rows per digit and 68 "
             "Q, P and shadow limbs");
    gl_check_security(c);
    return c;
}

namespace cuda_gl {

GLBootstrapLayout gl_device_bts16_layout_of(const GLParamsConfig& params) {
    const auto& counts = params.level_q_counts;
    const size_t circuit = kGlBts16ApplicationFloorLogicalLevel + params.bootstrap_mult_levels;
    gl_device_require(params.bootstrap_mult_levels && circuit < counts.size(), "the parameters plan no bootstrap");
    return {.mult_levels = params.bootstrap_mult_levels, .log_scale = static_cast<size_t>(std::llround(params.log_scale)),
            .log_mod1_scale = params.bootstrap_shape.mod1_bits, .stc_input_level = counts[kGlBts16ApplicationFloorLogicalLevel] - 1,
            .circuit_output_level = counts[circuit] - 1, .mod1_input_level = circuit + params.bootstrap_shape.mod1_depth(),
            .level_q_counts = counts,
            .level_sprout_bits = params.level_sprout_bits, .q_moduli = params.explicit_q_moduli, .p_moduli = params.explicit_p_moduli};
}

GLRescalePlan gl_device_scale_table(const GLParamsConfig& params, const std::vector<uint64_t>& q_moduli,
                                    const std::vector<size_t>& q_count_by_logical,
                                    const std::vector<uint8_t>& sprout_bits_by_logical, size_t anchor) {
    const size_t levels = q_count_by_logical.size();
    gl_device_require(levels != 0 && sprout_bits_by_logical.size() == levels && anchor < levels,
        "gl_device_scale_table: invalid logical layout");
    const size_t bits = static_cast<size_t>(params.log_scale);
    GLRescalePlan t = gl_device_make_mod1_rescale_plan(q_moduli, q_count_by_logical, sprout_bits_by_logical, bits);
    t.scales.assign(levels, 0.0L);
    t.scales[anchor] = std::ldexp(1.0L, static_cast<int>(bits));
    for (size_t l = anchor; l > 0; --l) t.scales[l - 1] = t.scales[l] * t.scales[l] / t.divisors[l];
    for (size_t l = anchor; l + 1 < levels; ++l) t.scales[l + 1] = std::sqrt(t.scales[l] * t.divisors[l + 1]);
    return t;
}

GLBootstrapLayout gl_device_bts16_layout_at(GLBootstrapLayout layout, size_t output_level,
                                            std::vector<uint64_t> q_moduli) {
    auto& counts = layout.level_q_counts;
    const auto at = [&](size_t physical) {
        return static_cast<size_t>(std::find(counts.begin(), counts.end(), physical + 1) - counts.begin());
    };
    const size_t first = at(output_level), last = at(layout.circuit_output_level);
    gl_device_require(first < last && last < counts.size() && counts[first] < counts[first + 1],
        "gl_device_bts16_layout_at: the output level is not an application boundary below the circuit output");
    const size_t skipped = counts[last] - counts[first] - 1;
    for (size_t i = last + 1; i < counts.size(); ++i) counts[i] -= skipped;
    counts[last] = counts[first] + 1;
    layout.level_sprout_bits[last] = 0;
    const auto drop = [&](auto& v) { v.erase(v.begin() + first + 1, v.begin() + last); };
    drop(counts);
    drop(layout.level_sprout_bits);
    layout.mult_levels -= last - first - 1;
    layout.mod1_input_level -= last - first - 1;
    layout.landing_level = output_level;
    layout.circuit_output_level = output_level + 1;
    gl_device_require(q_moduli.size() == counts.back(), "gl_device_bts16_layout_at: the view's Q primes do not fit");
    layout.q_moduli = std::move(q_moduli);
    return layout;
}

GLRescalePlan gl_device_make_mod1_rescale_plan(const std::vector<uint64_t>& q, const std::vector<size_t>& q_count_by_logical,
                                               const std::vector<uint8_t>& sprout_bits_by_logical, size_t log_scale_bits) {
    const size_t levels = q_count_by_logical.size();
    gl_device_require(levels != 0 && sprout_bits_by_logical.size() == levels, "gl_device_make_mod1_rescale_plan: invalid grid");
    const long double target = std::ldexp(1.0L, static_cast<int>(log_scale_bits));
    GLRescalePlan plan{.log_scale_bits = log_scale_bits, .physical_level_by_logical = std::vector<size_t>(levels),
                       .prescales = std::vector<uint64_t>(levels, 1), .sprout_bits_by_logical_level = sprout_bits_by_logical,
                       .divisors = std::vector<long double>(levels, 1.0L)};
    for (size_t l = 0, previous = 0; l < levels; previous = q_count_by_logical[l++]) {
        const size_t top = q_count_by_logical[l] - 1;
        if (q_count_by_logical[l] <= previous || top >= q.size())
            throw std::invalid_argument("gl_device_make_mod1_rescale_plan: Q counts must increase within the chain's " +
                                        std::to_string(q.size()) + " units");
        plan.physical_level_by_logical[l] = top;
        long double product = 1.0L;
        for (size_t u = previous; u <= top; ++u) product *= static_cast<long double>(q[u]);
        if (l) product = std::ldexp(product, int{sprout_bits_by_logical[l]} - sprout_bits_by_logical[l - 1]);
        if (l == 0 && product >= std::ldexp(1.0L, 62)) {
            plan.divisors[0] = target;
            continue;
        }
        const long double leftover = product / target;
        if (leftover < 1.5L && product >= std::ldexp(1.0L, 62))
            throw std::invalid_argument("gl_device_make_mod1_rescale_plan: a level group wider than 62 bits needs a "
                                        "prescale, but the target width leaves none");
        if (leftover >= 1.5L) plan.prescales[l] = static_cast<uint64_t>(std::llroundl(leftover));
        plan.divisors[l] = product / static_cast<long double>(plan.prescales[l]);
    }
    return plan;
}

}  // namespace cuda_gl
