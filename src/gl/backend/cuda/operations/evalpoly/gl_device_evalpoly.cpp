#include "runtime/gl_device_require.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include <algorithm>
#include <cstring>
#include <functional>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>
#include "runtime/gl_device_array.hpp"

#include "runtime/cuda_check.cuh"
#include "math/modular/smod.cuh"
#include "runtime/gl_device_plane_ops.hpp"
#include "runtime/gl_device_batch.cuh"
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_ciphertext_shape.hpp"
#include "operations/core/gl_device_operation_internal.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/keyswitch/gl_device_keyswitch.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "operations/core/gl_device_y_tile.hpp"
#include "operations/arith/gl_device_scalar_internal.hpp"
#include "operations/evalpoly/gl_device_evalpoly_kernels.hpp"
#include "math/elementwise/gl_elementwise.hpp"

namespace cuda_gl {
namespace {

// Chebyshev BSGS: sum_k c_k T_k(x) by a Paterson-Stockmeyer tree.

using Moduli = std::vector<long double>;

inline size_t polynomial_depth(size_t degree) {
    return degree <= 1 ? 0 : std::bit_width(degree) - 1;
}

inline size_t trim_polynomial_degree(std::span<const double> coeffs, const char* label) {
    if (coeffs.empty()) throw std::invalid_argument(std::string(label) + ": polynomial must have coefficients");
    for (const double coeff : coeffs)
        if (!std::isfinite(coeff)) throw std::invalid_argument(std::string(label) + ": non-finite coefficient");
    for (size_t i = coeffs.size(); i > 0; --i)
        if (coeffs[i - 1] != 0.0) return i - 1;
    return 0;
}

inline bool polynomial_is_even(std::span<const double> coeffs) {
    for (size_t i = 1; i < coeffs.size(); i += 2)
        if (coeffs[i] != 0.0) return false;
    return true;
}

inline bool polynomial_is_odd(std::span<const double> coeffs) {
    for (size_t i = 0; i < coeffs.size(); i += 2)
        if (coeffs[i] != 0.0) return false;
    return true;
}

inline size_t optimal_power_of_two_split_log(size_t log_degree) {
    const size_t log_split = log_degree >> 1;
    const size_t a = (size_t{1} << log_split) + (size_t{1} << (log_degree - log_split)) + log_degree - log_split - 3;
    const size_t b =
        (size_t{1} << (log_split + 1)) + (size_t{1} << (log_degree - log_split - 1)) + log_degree - log_split - 4;
    return a > b ? log_split + 1 : log_split;
}

inline std::pair<size_t, size_t> split_chebyshev_degree(size_t degree) {
    if (degree == 0) throw std::invalid_argument("chebyshev_bsgs: cannot split degree zero");
    if ((degree & (degree - 1)) == 0) return {degree >> 1, degree >> 1};
    const size_t k = std::bit_width(degree - 1) - 1;
    return {(size_t{1} << k) - 1, degree + 1 - (size_t{1} << k)};
}

struct SimOperand {
    size_t level = 0;
    long double scale = 0.0L;
};

struct SimEvaluator {
    const Moduli& moduli;

    void rescale(SimOperand& operand) const {
        operand.scale /= moduli[operand.level];
        --operand.level;
    }
    SimOperand mul_new(const SimOperand& lhs, const SimOperand& rhs) const {
        return {std::min(lhs.level, rhs.level), lhs.scale * rhs.scale};
    }
    std::pair<size_t, long double> baby_step(bool lead, size_t level, long double scale) const {
        return {level, lead ? scale * moduli[level] : scale};
    }
    // The divisor stays long double: the rescale plan's divisors (units / 2^grow) are not integers.
    std::pair<size_t, long double> giant_step(bool lead, size_t level, long double scale,
                                              long double xpow_scale) const {
        const long double qi = lead ? moduli[level] : moduli[level + 1];
        return {level + 1, scale * qi / xpow_scale};
    }
};

using SimPowerBasis = std::map<size_t, SimOperand>;

inline void sim_gen_power(size_t n, SimPowerBasis& power_basis, const SimEvaluator& evaluator) {
    if (n < 2 || power_basis.contains(n)) return;
    const auto [a, b] = split_chebyshev_degree(n);
    sim_gen_power(a, power_basis, evaluator);
    sim_gen_power(b, power_basis, evaluator);
    power_basis[n] = evaluator.mul_new(power_basis.at(a), power_basis.at(b));
    evaluator.rescale(power_basis.at(n));
}

struct Polynomial {
    std::vector<double> coeffs;
    size_t max_degree = 0;
    bool lead = true;
    size_t level = 0;
    long double scale = 0.0L;
    bool is_even = false;
    bool is_odd = false;

    size_t degree() const { return coeffs.empty() ? 0 : coeffs.size() - 1; }
};

inline std::pair<Polynomial, Polynomial> factorize_polynomial(const Polynomial& poly, size_t split_degree) {
    const size_t degree = poly.degree();
    if (split_degree < (degree >> 1)) throw std::invalid_argument("chebyshev_bsgs: invalid recursive PS split");
    Polynomial quotient, remainder;
    quotient.coeffs.assign(degree - split_degree + 1, 0.0);
    remainder.coeffs.assign(split_degree, 0.0);
    for (size_t i = 0; i < split_degree && i < poly.coeffs.size(); ++i) remainder.coeffs[i] = poly.coeffs[i];
    if (split_degree < poly.coeffs.size()) quotient.coeffs[0] = poly.coeffs[split_degree];
    for (size_t i = split_degree + 1, j = 1; i <= degree; ++i, ++j) {
        const double coeff = poly.coeffs[i];
        if (coeff == 0.0) continue;
        quotient.coeffs[i - split_degree] += 2.0 * coeff;
        remainder.coeffs[split_degree - j] -= coeff;
    }
    quotient.max_degree = poly.max_degree;
    quotient.lead = poly.lead;
    quotient.is_even = poly.is_even;
    quotient.is_odd = poly.is_odd;
    remainder.max_degree = poly.max_degree == degree ? (split_degree == 0 ? 0 : split_degree - 1)
                                                     : poly.max_degree - (degree - split_degree + 1);
    remainder.lead = false;
    remainder.is_even = poly.is_even;
    remainder.is_odd = poly.is_odd;
    return {std::move(quotient), std::move(remainder)};
}

constexpr size_t kNoNode = std::numeric_limits<size_t>::max();

// A leaf series, or a merge high T_xpow + low; children come before their parent, so the root is last.
struct PSNode {
    Polynomial leaf;
    size_t xpow = 0, high = 0, low = 0, parent = kNoNode;
};

struct PatersonStockmeyerPolynomial {
    size_t base = 0;
    std::vector<PSNode> nodes;
    std::map<size_t, size_t> giant_uses, term_uses;  // merges per giant power, leaves per term (T1 in every leaf)
};

inline bool parity_term(const Polynomial& poly, size_t exp) {
    return (!poly.is_even && !poly.is_odd) || ((exp & 1U) == 0U && poly.is_even) || ((exp & 1U) == 1U && poly.is_odd);
}

inline std::pair<size_t, SimOperand> recurse_ps(size_t log_split, size_t target_level, const Polynomial& poly,
                                                const SimPowerBasis& power_basis, long double output_scale,
                                                const SimEvaluator& evaluator, PatersonStockmeyerPolynomial& ps) {
    const size_t degree = poly.degree();
    const size_t base = size_t{1} << log_split;
    // An inner quotient of exactly the base degree is a leaf on T_base.
    if (degree < base || (degree == base && poly.max_degree != degree)) {
        if (degree < base && poly.lead && log_split > 1 &&
            poly.max_degree > ((size_t{1} << std::bit_width(poly.max_degree)) - (size_t{1} << (log_split - 1)))) {
            return recurse_ps(optimal_power_of_two_split_log(std::bit_width(degree)), target_level, poly,
                              power_basis, output_scale, evaluator, ps);
        }
        auto leaf = poly;
        const auto [level, scale] = evaluator.baby_step(leaf.lead, target_level, output_scale);
        leaf.level = level;
        leaf.scale = scale;
        ++ps.term_uses[1];
        for (size_t n = 2; n < leaf.coeffs.size(); ++n)
            if (leaf.coeffs[n] != 0.0) ++ps.term_uses[n];
        ps.nodes.push_back({std::move(leaf)});
        return {ps.nodes.size() - 1, SimOperand{level, scale}};
    }
    size_t next_power = base;
    while (next_power < (degree >> 1) + 1) next_power <<= 1;
    const auto& xpow = power_basis.at(next_power);
    auto [quotient, remainder] = factorize_polynomial(poly, next_power);
    if (!quotient.degree()) {  // c T_np joins the remainder's leaf at this node's level
        remainder.lead = poly.lead, remainder.max_degree = poly.max_degree;
        const auto [root, res] = recurse_ps(log_split, target_level, remainder, power_basis, output_scale, evaluator, ps);
        size_t leaf = root;
        while (ps.nodes[leaf].xpow) leaf = ps.nodes[leaf].low;
        auto& coeffs = ps.nodes[leaf].leaf.coeffs;
        coeffs.resize(next_power + 1);
        coeffs[next_power] = quotient.coeffs[0];
        ++ps.term_uses[next_power];
        return {root, res};
    }
    const auto [level_new, scale_new] = evaluator.giant_step(poly.lead, target_level, output_scale, xpow.scale);
    auto [high, res] = recurse_ps(log_split, level_new, quotient, power_basis, scale_new, evaluator, ps);
    evaluator.rescale(res);
    res = evaluator.mul_new(res, xpow);
    const auto [low, tmp] = recurse_ps(log_split, target_level, remainder, power_basis, res.scale, evaluator, ps);
    if (!scales_close(res.scale, tmp.scale)) throw std::runtime_error("chebyshev_bsgs: simulated PS scale mismatch");
    ++ps.giant_uses[next_power];
    ps.nodes[high].parent = ps.nodes[low].parent = ps.nodes.size();
    ps.nodes.push_back({.xpow = next_power, .high = high, .low = low});
    return {ps.nodes.size() - 1, res};
}

inline PatersonStockmeyerPolynomial make_ps_polynomial(const Moduli& moduli, const Polynomial& polynomial,
                                                       size_t input_level, long double input_scale,
                                                       long double output_scale, size_t log_split) {
    const size_t degree = polynomial.degree();
    const SimEvaluator evaluator{moduli};
    SimPowerBasis power_basis;
    power_basis[1] = SimOperand{input_level, input_scale};
    sim_gen_power(size_t{1} << std::bit_width(degree), power_basis, evaluator);
    PatersonStockmeyerPolynomial ps{size_t{1} << log_split};
    (void)recurse_ps(log_split, input_level - polynomial_depth(degree), polynomial, power_basis, output_scale,
                     evaluator, ps);
    return ps;
}

// A split's relinearizations and products: one each per power (giant, baby or leaf term), one product per merge, and
// one relinearization per lazy merge consumed as a high child or as the root.
inline std::pair<size_t, size_t> plan_cost(const Polynomial& poly, const PatersonStockmeyerPolynomial& ps) {
    std::set<size_t> powers;
    const std::function<void(size_t)> add = [&](size_t n) {
        if (n < 2 || !powers.insert(n).second) return;
        const auto [a, b] = split_chebyshev_degree(n);
        add(a), add(b), add(a > b ? a - b : b - a);
    };
    for (size_t i = ps.base - 1; i > 2; --i)
        if (parity_term(poly, i)) add(i);
    size_t merges = 0, lazy = 0;
    for (size_t i = 0; i < ps.nodes.size(); ++i) {
        for (size_t exp = 2; !ps.nodes[i].xpow && exp < ps.nodes[i].leaf.coeffs.size(); ++exp)
            if (ps.nodes[i].leaf.coeffs[exp] != 0.0 && parity_term(ps.nodes[i].leaf, exp)) add(exp);
        if (!ps.nodes[i].xpow) continue;
        const size_t p = ps.nodes[i].parent;
        add(ps.nodes[i].xpow), ++merges, lazy += p == kNoNode || ps.nodes[p].high == i;
    }
    return {powers.size() + lazy, powers.size() + merges};
}

void validate_poly_plan(const GLRescalePlan& plan) {
    const size_t n = plan.physical_level_by_logical.size();
    if (!n || plan.prescales.size() != n ||
        plan.sprout_bits_by_logical_level.size() != n ||
        plan.divisors.size() != n)
        throw std::invalid_argument("cuda_gl polynomial: malformed rescale plan");
    for (size_t i = 0; i < n; ++i) {
        if (!plan.prescales[i] ||
            !std::isfinite(plan.divisors[i]) ||
            plan.divisors[i] <= 0 ||
            (i && plan.physical_level_by_logical[i] <= plan.physical_level_by_logical[i - 1]))
            throw std::invalid_argument("cuda_gl polynomial: invalid rational rescale");
    }
}

long double poly_scale(const GLDeviceCiphertext& ct) {
    return ct.logical_scale > 0 ? ct.logical_scale : ct.scale;
}

size_t poly_level(const GLRescalePlan& plan, const GLDeviceCiphertext& ct) {
    const auto& levels = plan.physical_level_by_logical;
    const auto found = std::find(levels.begin(), levels.end(), ct.level);
    if (found == levels.end())
        throw std::invalid_argument("cuda_gl polynomial: ciphertext is between logical levels");
    return static_cast<size_t>(found - levels.begin());
}

GLRescaleStep next_rational_rescale(const GLRescalePlan& plan, const GLDeviceCiphertext& ct) {
    const size_t logical = poly_level(plan, ct);
    if (!logical) throw std::invalid_argument("cuda_gl polynomial: no rational rescale remains");
    const GLRescaleStep step = plan.step(logical);
    const long double divisor = plan.divisors.at(logical);
    if (step.target_level >= ct.level || !step.prescale || !std::isfinite(divisor) || divisor <= 0 ||
        (!ct.sprout_bits && !step.target_sprout_bits && ct.level - step.target_level > 3))
        throw std::invalid_argument("cuda_gl polynomial: invalid physical rational rescale");
    return step;
}

void apply_next_rational_rescale(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLRescalePlan& plan) {
    const long double logical_scale = poly_scale(ct) / plan.divisors.at(poly_level(plan, ct));
    gl_device_rescale_inplace(ctx, ct, next_rational_rescale(plan, ct));
    ct.logical_scale = logical_scale;
}

void align_poly_level(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
    const GLRescalePlan& plan, size_t target, bool mod1) {
    if (mod1) {
        gl_device_align_operand_inplace(ctx, ct, plan.physical_level_by_logical.at(target),
                                    plan.sprout_bits_by_logical_level.at(target));
        return;
    }
    const size_t input = poly_level(plan, ct);
    if (target > input) throw std::invalid_argument("cuda_gl polynomial: cannot raise a logical level");
    const long double logical_scale = poly_scale(ct);
    for (size_t current = input; current > target; --current) {
        // Dropping Q limbs and masking the sprout is exact; only a sprout grow rescales.
        size_t lowest = target;
        while (lowest < current && plan.sprout_bits_by_logical_level[lowest] > ct.sprout_bits) ++lowest;
        if (lowest < current) {
            gl_device_align_operand_inplace(ctx, ct, plan.physical_level_by_logical[lowest],
                                            plan.sprout_bits_by_logical_level[lowest]);
            if ((current = lowest) == target) break;
        }
        const uint64_t restore = integer_scalar(plan.divisors.at(current),
                                                "cuda_gl polynomial modulus-switch restore");
        const auto step = next_rational_rescale(plan, ct);
        gl_device_require((!ct.sprout_bits && !step.target_sprout_bits) || ct.level - step.target_level <= kGlMaxDrops,
                          "cuda_gl polynomial: unsupported sprout alignment drops");
        gl_device_rescale_inplace(ctx, ct, step, restore);
        ct.logical_scale = logical_scale;
    }
}

struct PolyOps {
    GLDeviceContext& ctx;
    const GLRescalePlan& plan;
    bool mod1 = false;
    mutable size_t keyswitches = 0;  // checked against the plan

    const std::vector<long double>& moduli() const {
        return plan.divisors;
    }
    GLDeviceCiphertext clone(const GLDeviceCiphertext& ct) const {
        return gl_device_clone(ctx, ct);
    }
    size_t level(const GLDeviceCiphertext& ct) const { return poly_level(plan, ct); }
    long double scale(const GLDeviceCiphertext& ct) const { return poly_scale(ct); }
    void set_scale(GLDeviceCiphertext& ct, long double scale) const {
        if (!mod1) ct.scale = scale;
        ct.logical_scale = scale;
    }
    void drop_to_level_inplace(GLDeviceCiphertext& ct, size_t level) const {
        align_poly_level(ctx, ct, plan, level, mod1);
    }
    bool drop_needs_rescale(const GLDeviceCiphertext& ct, size_t level) const {
        return !mod1 && level < poly_level(plan, ct) && plan.sprout_bits_by_logical_level[level] > ct.sprout_bits;
    }
    size_t physical(size_t logical) const {
        return plan.physical_level_by_logical.at(logical);
    }
    uint8_t sprout_bits(size_t logical) const {
        return plan.sprout_bits_by_logical_level.at(logical);
    }
    GLDeviceCiphertext zero_like(const GLDeviceCiphertext& ref,
                                 size_t level,
                                 long double scale) const {
        GLDeviceCiphertext out = cuda_gl::gl_device_zero_like(
            ctx, ref, physical(level), scale, sprout_bits(level));
        out.logical_scale = scale;
        return out;
    }
    void add_constant_inplace(GLDeviceCiphertext& ct, double constant) const {
        gl_device_add_real_constant_eval_xw_inplace(ctx, ct, constant, ct.scale);
    }
    void add_inplace(GLDeviceCiphertext& lhs, const GLDeviceCiphertext& rhs) const {
        if (mod1) return gl_device_add_aligned(ctx, lhs, rhs);
        const size_t target = std::min(level(lhs), level(rhs));
        drop_to_level_inplace(lhs, target);
        std::optional<GLDeviceCiphertext> owned;
        gl_device_add_aligned(ctx, lhs, aligned_read(rhs, target, owned));
    }
    bool can_borrow_at(const GLDeviceCiphertext& src, size_t target) const {
        return src.level >= physical(target) && src.sprout_bits >= sprout_bits(target);
    }
    const GLDeviceCiphertext& aligned_read(const GLDeviceCiphertext& src, size_t target,
                                           std::optional<GLDeviceCiphertext>& owned, bool preserve_higher_sprout_bits = false) const {
        if (!mod1 &&
            !can_borrow_at(src, target) &&
            (src.level != physical(target) || (preserve_higher_sprout_bits ? src.sprout_bits < sprout_bits(target) : src.sprout_bits != sprout_bits(target)))) {
            owned.emplace(clone(src));
            drop_to_level_inplace(*owned, target);
            if (preserve_higher_sprout_bits) gl_device_align_sprout_bits_inplace(ctx, *owned, sprout_bits(target));
            return *owned;
        }
        return src;
    }
    void mul_inplace(GLDeviceCiphertext& lhs, GLDeviceCiphertext& rhs) const {
        if (!mod1) {
            const uint8_t planned_sprout_bits = sprout_bits(level(lhs));
            gl_device_align_sprout_bits_inplace(ctx, lhs, planned_sprout_bits);
            gl_device_align_sprout_bits_inplace(ctx, rhs, planned_sprout_bits);
        }
        gl_device_mult_inplace(ctx, lhs, rhs);
    }
    // high T_xpow plus a deferred leaf (scalars at the leaf's level) or the low child (mixed scales) in one pass.
    bool merge_inplace(GLDeviceCiphertext& lhs, const GLDeviceCiphertext& rhs, const GLAffineTerms& terms,
                       const Polynomial* leaf) const {
        return gl_device_try_tensor_affine_inplace(ctx, lhs, rhs, terms,
            leaf ? physical(leaf->level) : std::min(lhs.level, terms.sources[0]->level),
            leaf ? plan.divisors.at(leaf->level) : 0);
    }
    void relinearize_inplace(GLDeviceCiphertext& ct) const {
        ++keyswitches;
        gl_device_relin_inplace(ctx, ct);
    }
    // The fused tail declines at level 0 or off the planned sprout.
    void relin_rescale_inplace(GLDeviceCiphertext& ct) const {
        if (ct.comp_count() == 3 && fused_relinearize_rescale_inplace(ct)) return;
        if (ct.comp_count() == 3) relinearize_inplace(ct);
        rescale_inplace(ct);
    }
    GLDeviceCiphertext fused_product_affine_rescale(
        const GLDeviceCiphertext& lhs, const GLDeviceCiphertext& rhs, size_t target,
        const GLDeviceCiphertext* correction, uint64_t correction_ratio,
        double constant, long double product_scale) const {
        gl_device_require(std::isfinite(product_scale) && product_scale > 0,
            "cuda_gl polynomial: invalid logical product scale");
        std::optional<GLDeviceCiphertext> lhs_owned, rhs_owned, correction_owned;
        const auto& l = aligned_read(lhs, target, lhs_owned, true);
        const auto& r = &lhs == &rhs ? l : aligned_read(rhs, target, rhs_owned, true);
        GLDeviceCiphertext out;
        out.level = physical(target);
        out.sprout_bits = sprout_bits(target);
        ++keyswitches;
        gl_device_product(ctx, out, l, r, next_rational_rescale(plan, out),
            {2, correction ? &aligned_read(*correction, target, correction_owned, true) : nullptr, constant,
             correction_ratio});
        out.exact_scale = GLExactScale{};
        return out;
    }
    void fused_product_affine_rescale_inplace(
        GLDeviceCiphertext& lhs,
        const GLDeviceCiphertext& rhs_in,
        bool square,
        const GLDeviceCiphertext* correction_in,
        uint64_t correction_ratio,
        double constant,
        long double product_scale,
        uint64_t factor = 2) const {
        gl_device_require(std::isfinite(product_scale) && product_scale > 0,
                          "cuda_gl polynomial: invalid logical product scale");
        const size_t target = level(lhs);
        if (!mod1)
            gl_device_align_sprout_bits_inplace(ctx, lhs, sprout_bits(target));
        std::optional<GLDeviceCiphertext> rhs_owned, correction_owned;
        const auto& rhs = square ? lhs : aligned_read(rhs_in, target, rhs_owned, true);
        const auto* correction = correction_in
            ? &aligned_read(*correction_in, target, correction_owned, true) : nullptr;
        ++keyswitches;
        gl_device_product(ctx, lhs, lhs, rhs, next_rational_rescale(plan, lhs),
            {factor, correction, constant, correction_ratio});
        lhs.exact_scale = GLExactScale{};
    }
    bool fused_relinearize_rescale_inplace(GLDeviceCiphertext& ct) const {
        if (level(ct) == 0 || ct.sprout_bits != sprout_bits(level(ct))) return false;
        const auto step = next_rational_rescale(plan, ct);
        const long double logical_scale = scale(ct) / plan.divisors.at(level(ct));
        ++keyswitches;
        gl_device_relin_inplace(ctx, ct, &step);
        ct.logical_scale = logical_scale;
        return true;
    }
    void rescale_inplace(GLDeviceCiphertext& ct) const {
        apply_next_rational_rescale(ctx, ct, plan);
    }
    GLDeviceCiphertext align_for_add_with_polys(GLDeviceCiphertext ct,
                                              size_t level,
                                              long double scale,
                                              size_t polys) const {
        if (!mod1) {
            drop_to_level_inplace(ct, level);
        }
        const long double physical_scale = ct.scale;
        const uint8_t common_sprout_bits = sprout_bits(level);
        GLDeviceCiphertext out = gl_device_align_affine_input(
            ctx, std::move(ct), physical(level), physical_scale, polys,
            common_sprout_bits);
        out.logical_scale = scale;
        return out;
    }
    bool needs_alignment_for_add(const GLDeviceCiphertext& source, size_t target, bool preserve) const {
        return !mod1 && (source.sprout_bits || sprout_bits(target)) &&
            source.comp_count() == 2 && source.level > physical(target) &&
            source.sprout_bits == sprout_bits(level(source)) && (!preserve || !can_borrow_at(source, target));
    }
    std::optional<GLDeviceCiphertext> linear_combination_for_add(
        std::span<const GLDeviceCiphertext* const> sources,
        std::span<const double> scalars,
        double constant,
        size_t target_level,
        long double target_scale, const GLRescaleStep* tail = nullptr) const {
        const uint8_t target_sprout_bits = !mod1 ? sprout_bits(target_level) : 0;
        std::vector<const GLDeviceCiphertext*> aligned(sources.begin(), sources.end());
        std::vector<std::optional<GLDeviceCiphertext>> owned(target_sprout_bits ? sources.size() : 0);
        if (target_sprout_bits) for (size_t i = 0; i < sources.size(); ++i) {
            if (!sources[i]) return std::nullopt;
            aligned[i] = &aligned_read(*sources[i], target_level, owned[i]);
        }
        auto out = gl_device_try_linear_combination(
            ctx, {aligned, scalars, constant}, physical(target_level),
            target_scale, plan.divisors.at(target_level), target_sprout_bits, tail);
        if (out) out->logical_scale = target_scale;
        return out;
    }
    GLDeviceCiphertext evaluate_linear_combination(
        const GLDeviceCiphertext& reference,
        std::span<const GLDeviceCiphertext* const> sources,
        std::span<const double> scalars, double constant,
        size_t target_level, long double target_scale) const {
        if (sources.empty()) {
            auto out = zero_like(reference, target_level, target_scale);
            if (constant != 0) add_constant_inplace(out, constant);
            return out;
        }
        auto out = linear_combination_for_add(sources, scalars, constant, target_level, target_scale);
        gl_device_require(out.has_value(), "cuda_gl polynomial: invalid affine leaf boundary");
        return std::move(*out);
    }
    std::optional<GLDeviceCiphertext> linear_combination_rescaled_for_add(
        std::span<const GLDeviceCiphertext* const> sources,
        std::span<const double> scalars,
        double constant,
        size_t target_level,
        long double target_scale) const {
        if (target_level == 0 || target_level >= plan.physical_level_by_logical.size()) return std::nullopt;
        if (mod1 &&
            (sprout_bits(target_level) || sprout_bits(target_level - 1))) return std::nullopt;
        const GLRescaleStep tail{physical(target_level - 1), sprout_bits(target_level - 1),
            plan.prescales.at(target_level)};
        auto out = linear_combination_for_add(sources, scalars, constant, target_level, target_scale, &tail);
        if (out) out->logical_scale = target_scale / plan.divisors.at(target_level);
        return out;
    }
};

class PowerBasis {
public:
    PowerBasis(const PolyOps& ops, GLDeviceCiphertext&& input) : ops_(ops) { values_.emplace(1, std::move(input)); }

    // One product-source keyswitch per node: d2 into ModUp, b/2 into d0/d1, the outer 2 and rescale into ModDown.
    void gen_power(size_t n) {
        if (n < 2 || values_.contains(n)) return;
        const auto [a, b] = split_chebyshev_degree(n);
        gen_power(a);
        gen_power(b);
        const size_t level = std::min(ops_.level(values_.at(a)), ops_.level(values_.at(b)));
        // The planner's scales: s_a s_b, then over the level's divisor.
        const long double product_value = ops_.scale(values_.at(a)) * ops_.scale(values_.at(b));
        const size_t c = a > b ? a - b : b - a;
        // A correction built here joins through aligned copies.
        const bool borrow = c == 0 || values_.contains(c);
        std::optional<GLDeviceCiphertext> lhs_owned, rhs_owned, correction;
        const auto dropped = [&](size_t node, std::optional<GLDeviceCiphertext>& owned) {
            owned.emplace(ops_.clone(values_.at(node)));
            const bool costly = ops_.drop_needs_rescale(values_.at(node), level);
            ops_.drop_to_level_inplace(*owned, level);
            if (costly) grown_.insert_or_assign(node, ops_.clone(*owned));
        };
        if (!borrow) dropped(a, lhs_owned), dropped(b, rhs_owned);
        uint64_t exact_ratio = 0;
        if (c != 0) {
            gen_power(c);
            const long double correction_scale = ops_.scale(values_.at(c));
            exact_ratio = static_cast<uint64_t>(std::floor(product_value / correction_scale));
            if (!borrow) {
                correction.emplace(ops_.clone(values_.at(c)));
                ops_.set_scale(*correction, correction_scale);
                *correction = ops_.align_for_add_with_polys(std::move(*correction), level, correction_scale, 2);
            }
        }
        const GLDeviceCiphertext* correction_ref = c == 0 ? nullptr : correction ? &*correction : &values_.at(c);
        const double constant = c == 0 ? -1.0 : 0.0;
        GLDeviceCiphertext out;
        if (borrow) {
            out = ops_.fused_product_affine_rescale(values_.at(a), values_.at(b), level, correction_ref, exact_ratio,
                                                    constant, product_value);
        } else {
            out = std::move(*lhs_owned);
            ops_.fused_product_affine_rescale_inplace(out, *rhs_owned, false, correction_ref, exact_ratio, constant,
                                                      product_value);
        }
        ops_.set_scale(out, product_value / ops_.moduli()[level]);
        values_.insert_or_assign(n, std::move(out));
    }

    const GLDeviceCiphertext& at(size_t n) const { return values_.at(n); }

    const GLDeviceCiphertext& for_leaf(size_t n) const {
        const auto found = leaf_values_.find(n);
        return found == leaf_values_.end() ? at(n) : found->second;
    }

    void lower_for_leaf(const Polynomial& leaf, const std::map<size_t, size_t>& giant_uses) {
        const size_t level = leaf.level;
        for (auto& [n, source] : values_) {
            if (n >= leaf.coeffs.size()) break;
            if (leaf.coeffs[n] == 0.0) continue;
            const auto giant = giant_uses.find(n);
            const bool preserve = giant != giant_uses.end() && giant->second != 0;
            auto lowered = leaf_values_.find(n);
            if (!preserve && lowered != leaf_values_.end()) {
                source = std::move(lowered->second);
                leaf_values_.erase(lowered);
            }
            const auto& current = for_leaf(n);
            if (!ops_.needs_alignment_for_add(current, level, preserve)) continue;
            auto grown = grown_.find(n);
            const bool reuse = grown != grown_.end() && ops_.level(grown->second) >= level &&
                               ops_.level(grown->second) < ops_.level(current);
            if (preserve && !leaf_values_.contains(n))
                leaf_values_.emplace(n, reuse ? std::move(grown->second) : ops_.clone(source));
            else if (reuse)
                (preserve ? leaf_values_.at(n) : source) = std::move(grown->second);
            if (grown != grown_.end()) grown_.erase(grown);
            ops_.drop_to_level_inplace(preserve ? leaf_values_.at(n) : source, level);
        }
    }

    // T_n at a merge's level: a view when sprout-free, else an aligned copy (T_n itself at its last use).
    GLDeviceCiphertext giant(size_t n, size_t level, bool last) {
        auto& power = values_.at(n);
        GLDeviceCiphertext out = !power.sprout_limb_count && !ops_.sprout_bits(level)
            ? gl_device_y_tile_view(power, 0, power.comps[0]->y_extent()) : last ? std::move(power) : ops_.clone(power);
        if (last) release(n);
        ops_.drop_to_level_inplace(out, level);
        return out;
    }

    void release(size_t n, bool keep_original = false) {
        leaf_values_.erase(n);
        grown_.erase(n);
        if (!keep_original) values_.erase(n);
    }

private:
    const PolyOps& ops_;
    std::map<size_t, GLDeviceCiphertext> values_;
    std::map<size_t, GLDeviceCiphertext> leaf_values_;
    std::map<size_t, GLDeviceCiphertext> grown_;
};

// u = T2(x) consumes x, so x and a clone are never alive together.
GLDeviceCiphertext make_chebyshev_t2_owned(const PolyOps& ops, GLDeviceCiphertext input) {
    const long double product = ops.scale(input) * ops.scale(input);
    const size_t level = ops.level(input);
    ops.fused_product_affine_rescale_inplace(input, input, true, nullptr, 0, -1.0, product);
    ops.set_scale(input, product / ops.moduli()[level]);
    return input;
}

struct BabyStep {
    std::optional<GLDeviceCiphertext> value;
    bool rescaled = false;
    const Polynomial* deferred_polynomial = nullptr;
};

auto polynomial_terms(const Polynomial& polynomial, const PowerBasis& power_basis) {
    std::vector<const GLDeviceCiphertext*> sources;
    std::vector<double> scalars;
    for (size_t exp = polynomial.degree(); exp > 0; --exp) {
        if (polynomial.coeffs[exp] == 0.0 || !parity_term(polynomial, exp)) continue;
        sources.push_back(&power_basis.for_leaf(exp));
        scalars.push_back(polynomial.coeffs[exp]);
    }
    return std::pair{std::move(sources), std::move(scalars)};
}

GLDeviceCiphertext evaluate_polynomial_from_power_basis(const PolyOps& ops, size_t target_level,
                                                        const Polynomial& polynomial, PowerBasis& power_basis) {
    auto [sources, scalars] = polynomial_terms(polynomial, power_basis);
    return ops.evaluate_linear_combination(power_basis.at(1), sources, scalars, polynomial.coeffs[0], target_level,
                                           polynomial.scale);
}

std::optional<GLDeviceCiphertext> evaluate_polynomial_rescaled_from_power_basis(
    const PolyOps& ops, size_t target_level, const Polynomial& polynomial, PowerBasis& power_basis) {
    auto [sources, scalars] = polynomial_terms(polynomial, power_basis);
    if (sources.empty()) return std::nullopt;
    return ops.linear_combination_rescaled_for_add(sources, scalars, polynomial.coeffs[0], target_level,
                                                   polynomial.scale);
}

void evaluate_monomial(const PolyOps& ops, GLDeviceCiphertext* even, const Polynomial* deferred_even,
                       PowerBasis& power_basis, GLDeviceCiphertext& odd, size_t degree, bool last,
                       bool odd_rescaled) {
    if (!odd_rescaled) ops.relin_rescale_inplace(odd);
    GLDeviceCiphertext xpow_aligned = power_basis.giant(degree, ops.level(odd), last);
    if (deferred_even != nullptr) {
        auto [sources, scalars] = polynomial_terms(*deferred_even, power_basis);
        if (!sources.empty() &&
            ops.merge_inplace(odd, xpow_aligned, {sources, scalars, deferred_even->coeffs[0]}, deferred_even))
            return;
    } else {
        const std::array<const GLDeviceCiphertext*, 1> sources{even};
        const std::array scalars{1.0};
        if (ops.merge_inplace(odd, xpow_aligned, {sources, scalars}, nullptr)) return;
    }
    ops.mul_inplace(odd, xpow_aligned);
    std::optional<GLDeviceCiphertext> materialized_even;
    if (deferred_even != nullptr) {
        materialized_even.emplace(
            evaluate_polynomial_from_power_basis(ops, deferred_even->level, *deferred_even, power_basis));
        even = &*materialized_even;
    }
    const long double even_scale = ops.scale(*even);
    const size_t even_polys = even->comp_count();
    auto even_aligned = ops.align_for_add_with_polys(std::move(*even), ops.level(odd), even_scale, even_polys);
    // Sibling simulations of the R(T2(x)) scale can differ by a few ulps; farther scales add by an integer lift.
    if (scales_close(ops.scale(even_aligned), ops.scale(odd), 0x1p-20L)) {
        const long double common_scale = std::max(ops.scale(even_aligned), ops.scale(odd));
        ops.set_scale(even_aligned, common_scale);
        ops.set_scale(odd, common_scale);
    }
    ops.add_inplace(odd, even_aligned);
}

GLDeviceCiphertext evaluate_ps_polynomial(const PolyOps& ops, const PatersonStockmeyerPolynomial& ps,
                                          PowerBasis& power_basis) {
    const auto& tree = ps.nodes;
    std::vector<BabyStep> nodes(tree.size());
    auto giant_uses = ps.giant_uses, scalar_uses = ps.term_uses;
    for (const auto& [degree, uses] : giant_uses) {
        power_basis.gen_power(degree);
        if (degree >= ps.base) break;
    }
    std::vector<size_t> order;
    for (size_t i = 0; i < tree.size(); ++i)
        if (!tree[i].xpow) order.push_back(i);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return tree[a].leaf.level > tree[b].leaf.level; });
    const auto retire_leaf = [&](size_t i) {
        const auto& leaf = tree[i].leaf;
        for (size_t n = 1; n < std::max(size_t{2}, leaf.coeffs.size()); ++n) {
            if (n != 1 && leaf.coeffs[n] == 0.0) continue;
            if (--scalar_uses.at(n) == 0) {
                const auto giant = giant_uses.find(n);
                power_basis.release(n, giant != giant_uses.end() && giant->second != 0);
            }
        }
    };
    const auto ready = [&](size_t i) { return nodes[i].value.has_value() || nodes[i].deferred_polynomial != nullptr; };
    for (size_t i : order) {
        const auto& leaf = tree[i].leaf;
        for (size_t exp = 2; exp < leaf.coeffs.size(); ++exp)
            if (leaf.coeffs[exp] != 0.0 && parity_term(leaf, exp)) power_basis.gen_power(exp);
        auto& step = nodes[i];
        power_basis.lower_for_leaf(leaf, giant_uses);
        const size_t p = tree[i].parent;
        // A low leaf of up to three terms joins its merge's tensor pass.
        if (p != kNoNode && tree[p].low == i && ready(tree[p].high) &&
            polynomial_terms(leaf, power_basis).first.size() <= kGlDeviceAffineChunkTerms)
            step.deferred_polynomial = &leaf;
        if (step.deferred_polynomial == nullptr) {
            if (p == kNoNode || tree[p].high == i) {
                step.value = evaluate_polynomial_rescaled_from_power_basis(ops, leaf.level, leaf, power_basis);
                step.rescaled = step.value.has_value();
            }
            if (!step.value) step.value = evaluate_polynomial_from_power_basis(ops, leaf.level, leaf, power_basis);
            retire_leaf(i);
        }
        for (size_t joined = p; joined != kNoNode; joined = tree[joined].parent) {
            const auto [low, high] = std::pair{tree[joined].low, tree[joined].high};
            if (!ready(low) || !ready(high)) break;
            auto& even = nodes[low];
            auto& odd = nodes[high];
            const size_t degree = tree[joined].xpow;
            power_basis.gen_power(degree);
            if (--giant_uses.at(degree) == 0) {
                for (const auto& [higher, uses] : giant_uses) {
                    if (higher > degree && uses != 0) {
                        power_basis.gen_power(degree << 1);
                        break;
                    }
                }
            }
            evaluate_monomial(ops, even.value ? &*even.value : nullptr, even.deferred_polynomial, power_basis,
                              *odd.value, degree, giant_uses.at(degree) == 0 && scalar_uses[degree] == 0, odd.rescaled);
            nodes[joined].value = std::move(odd.value);
            if (even.deferred_polynomial != nullptr) retire_leaf(low);
            even.value.reset();
            even.deferred_polynomial = nullptr;
            odd.value.reset();
        }
    }
    auto result = std::move(*nodes.back().value);
    if (!nodes.back().rescaled) ops.relin_rescale_inplace(result);
    return result;
}

// The split needing the fewest relinearizations, then products.
// The programs trim and validate the series and its depth.
GLDeviceCiphertext evaluate_preconditioned_owned(const PolyOps& ops, GLDeviceCiphertext mapped_x,
                                                 std::span<const double> coeffs, long double target_scale) {
    const size_t degree = coeffs.size() - 1;
    const size_t input_level = ops.level(mapped_x);
    const long double input_scale = ops.scale(mapped_x);

    Polynomial polynomial;
    polynomial.coeffs.assign(coeffs.begin(), coeffs.end());
    polynomial.max_degree = degree;
    polynomial.lead = true;
    polynomial.is_even = polynomial_is_even(coeffs);
    polynomial.is_odd = polynomial_is_odd(coeffs);

    std::optional<PatersonStockmeyerPolynomial> ps;
    std::pair<size_t, size_t> best{SIZE_MAX, SIZE_MAX};
    for (size_t split = 1; split < std::max<size_t>(2, std::bit_width(degree)); ++split) try {
        auto candidate = make_ps_polynomial(ops.moduli(), polynomial, input_level, input_scale, target_scale, split);
        if (const auto cost = plan_cost(polynomial, candidate); cost < best) best = cost, ps = std::move(candidate);
    } catch (const std::exception&) {
    }
    if (!ps) throw std::invalid_argument("chebyshev_bsgs: no split fits the polynomial");

    const size_t keyswitches = ops.keyswitches;
    PowerBasis power_basis(ops, std::move(mapped_x));
    // Building the top giant power here would keep the whole ladder alive.
    for (size_t i = ps->base - 1; i > 2; --i)
        if (parity_term(polynomial, i)) power_basis.gen_power(i);
    auto out = evaluate_ps_polynomial(ops, *ps, power_basis);
    gl_device_require<std::logic_error>(ops.keyswitches - keyswitches == best.first,
                                        "chebyshev_bsgs: the evaluation's keyswitches differ from its plan");
    ops.set_scale(out, target_scale);
    return out;
}

// An even series as R(T2(x)), R(u) = sum_j c[2j] T_j(u).
GLDeviceCiphertext evaluate_even_composed_preconditioned_owned(const PolyOps& ops, GLDeviceCiphertext mapped_x,
                                                               std::span<const double> coeffs,
                                                               long double target_scale) {
    std::vector<double> composed_coeffs(coeffs.size() / 2 + 1);
    for (size_t j = 0; j < composed_coeffs.size(); ++j) composed_coeffs[j] = coeffs[2 * j];
    auto u = make_chebyshev_t2_owned(ops, std::move(mapped_x));
    return evaluate_preconditioned_owned(ops, std::move(u), composed_coeffs, target_scale);
}


bool sprout_boundary(const GLDeviceCiphertext& ct) {
    return ct.side_limb_count == 0 && (ct.sprout_bits == 0) == (ct.sprout_limb_count == 0);
}

constexpr double kSproutSegmentBucketScale = 256.0;

size_t sprout_segment_bucket(GLDeviceContext& ctx,
                            const GLDeviceCiphertext& ct) {
    if (ct.sprout_limb_count == 0 || ct.sprout_bits == 0) return 0;
    const double active_bits = ct.active_sprout_segment_bits();
    gl_device_require_sprout_capacity(
        ctx, active_bits, "cuda_gl captured polynomial input");
    return static_cast<size_t>(std::ceil(active_bits * kSproutSegmentBucketScale));
}

void apply_sprout_segment_bucket(GLDeviceCiphertext& ct, size_t bucket) {
    if (ct.sprout_limb_count == 0 || ct.sprout_bits == 0) return;
    const double bits = static_cast<double>(bucket) /
        kSproutSegmentBucketScale;
    gl_device_require<std::logic_error>(!(bits < ct.sprout_bits),
        "cuda_gl Mod1 graft segment bucket is narrower than sprout_bits");
    ct.sprout_segment_bits = bits;
}

template <typename T>
void upload_replay_table(const GLDeviceBuffer& table,
                         const std::vector<T>& values, size_t count) {
    if (values.size() != count)
        throw std::logic_error("cuda_gl polynomial: replay boundary changed after capture");
    if (values.empty()) return;
    const auto* src = reinterpret_cast<const unsigned char*>(values.data());
    auto* dst = static_cast<unsigned char*>(table.get());
    const size_t total = count * sizeof(T);
    for (size_t offset = 0; offset < total; offset += kReplayTableChunkBytes) {
        GLReplayTableChunk chunk;
        const size_t bytes = std::min(kReplayTableChunkBytes, total - offset);
        std::memcpy(chunk.bytes.data(), src + offset, bytes);
        launch_write_replay_table(chunk, dst + offset, bytes);
    }
    GL_CUDA_CHECK_LAST();
}

struct PolyReplayEntry {
    bool ready = false;
    size_t y_extent = 1;
    uint64_t last_use = 0;
    GLGraph graph;
    std::vector<GLDeviceBuffer> graph_plane_owners;
    GLDeviceBuffer y_index, ingress, egress, conjugation_sources;
    size_t ingress_count = 0, egress_count = 0;
    std::array<GLDeviceCiphertext, 2> parts;
    GLDeviceCiphertext pair;
    GLDeviceCiphertext conjugated;
    std::array<std::vector<int32_t*>, 2> input_ptrs;
    GLCiphertextMetadata input_metadata, output_metadata;
};

std::vector<PartPlane> make_part_ingress(
    GLDeviceContext& ctx,
    const GLDeviceCiphertext& imag_full,
    const GLDeviceCiphertext& conjugated_full,
    const std::vector<int32_t*>& imag_slice,
    const std::vector<int32_t*>& real_slice,
    const GLCiphertextMetadata& input, double offset, long double scale, bool conjugated_input) {
    std::vector<PartPlane> planes;
    planes.reserve(2 * (input.level + 1 + input.sprout_limb_count) *
                   GLDevicePoly3D::kPartCount);
    size_t next = 0;
    for_each_ciphertext_plane_pair(
        imag_full, conjugated_full, input.level + 1,
        input.sprout_limb_count,
        [&](size_t c, GLCiphertextPlaneKind kind, size_t index, size_t part,
            const int32_t* imag, const int32_t* conjugated) {
            const size_t limb = gl_device_table_limb(ctx, kind, index);
            const auto& sm = ctx.tables().smod(limb);
            planes.push_back({imag, conjugated, real_slice.at(next), imag_slice.empty() ? nullptr : imag_slice.at(next),
                gl_device_dual_real_i_mont(ctx, limb, part, !conjugated_input), sm.q, sm.q_inv,
                c == 0 && offset != 0 ? scalar_to_mont(ctx, limb,
                    rounded_scaled_real_mod_q(offset, scale, sm.q)) : 0});
            ++next;
        });
    gl_device_require<std::logic_error>(next == real_slice.size() && (imag_slice.empty() || next == imag_slice.size()),
        "cuda_gl Mod1 direct ingress list is too long");
    return planes;
}

std::vector<PartPlane> make_part_egress(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& full,
    const GLDeviceCiphertext& real_slice,
    const GLDeviceCiphertext& imag_slice,
    bool negate = false) {
    std::vector<PartPlane> planes;
    planes.reserve(2 * (real_slice.limb_count() +
                        real_slice.sprout_limb_count) *
                   GLDevicePoly3D::kPartCount);
    for_each_ciphertext_plane_pair(
        real_slice, imag_slice, real_slice.limb_count(),
        real_slice.sprout_limb_count,
        [&](size_t c, GLCiphertextPlaneKind kind, size_t index, size_t part,
            const int32_t* real, const int32_t* imag) {
            const size_t limb = gl_device_table_limb(ctx, kind, index);
            const auto& sm = ctx.tables().smod(limb);
            planes.push_back({real, imag, ciphertext_plane(full, c, kind, index, part), nullptr,
                gl_device_dual_real_i_mont(ctx, limb, part, negate), sm.q, sm.q_inv});
        });
    return planes;
}

template <bool Ingress>
void launch_part_copy(const PolyReplayEntry& entry, size_t slice_elems) {
    const auto& table = Ingress ? entry.ingress : entry.egress;
    const size_t count = Ingress ? entry.ingress_count : entry.egress_count;
    launch_mod1_part(Ingress, static_cast<PartPlane*>(table.get()), count, slice_elems,
                     entry.y_extent, static_cast<unsigned*>(entry.y_index.get()));
}

std::vector<GLPlaneCopy> make_whole_ingress(
    const GLDeviceCiphertext& full,
    const std::vector<int32_t*>& tile_ptrs,
    const GLCiphertextMetadata& input) {
    const auto sources = ciphertext_planes(full, input.level + 1, input.sprout_limb_count);
    gl_device_require<std::logic_error>(sources.size() == tile_ptrs.size(),
        "cuda_gl eval_cheb ingress list length mismatch");
    std::vector<GLPlaneCopy> planes;
    for (size_t i = 0; i < sources.size(); ++i) planes.push_back({tile_ptrs[i], sources[i]});
    return planes;
}

auto poly_plan_key(const GLRescalePlan& p) {
    return std::make_tuple(p.log_scale_bits, p.physical_level_by_logical,
        p.prescales, p.sprout_bits_by_logical_level, p.divisors);
}

void retain_plane_owners(
    const GLDeviceCiphertext& ciphertext,
    std::vector<GLDeviceBuffer>& owners) {
    for (const auto& poly : ciphertext.comps)
        if (poly) owners.insert(owners.end(), poly->plane_owners().begin(), poly->plane_owners().end());
}

void initialize_replay_tile(
    GLDeviceContext& ctx,
    const GLDeviceCiphertext& source,
    size_t y_extent,
    size_t segment_bucket,
    GLDeviceCiphertext& tile,
    std::vector<int32_t*>& input_ptrs,
    std::vector<GLDeviceBuffer>& retained_owners) {
    tile = gl_device_allocate_y_slice_like(ctx, source, y_extent);
    apply_sprout_segment_bucket(tile, segment_bucket);
    input_ptrs = ciphertext_planes(tile, tile.limb_count(), tile.sprout_limb_count);
    retain_plane_owners(tile, retained_owners);
}

struct ProgramRegionTooSmall {
    size_t needed;
};

// Capture allocations come from the context's shared program region, so the graph owns no memory.
void capture_evalpoly_graph(GLDeviceContext& ctx, PolyReplayEntry& entry, const std::function<void()>& capture) {
    const size_t region_bytes = std::max<size_t>(ctx.graph_scratch_bytes(), size_t{1} << 21);
    if (!entry.graph.capture_programmatic(capture, ctx.graph_scratch(region_bytes), region_bytes))
        throw ProgramRegionTooSmall{entry.graph.needed_bytes()};
}

struct PolyProgram {
    std::vector<double> coefficients;
    const GLRescalePlan& plan;
    bool even = false;
    bool mod1 = false;
    bool grafted = false;
    size_t input_logical = 0;
    double input_offset = 0;
    long double input_scale = 0, body_scale = 0, output_scale = 0;
    std::vector<std::pair<double, double>> tail;
};

enum class PolyCacheScope { Bootstrap, Application };
// real_only returns p(re); conjugate_out also gets p(re) - i p(im); imag_out puts p(im) there.
struct PolyPartLayout {
    size_t count = 1, y_extent = 1;
    bool real_only = false;
    GLDeviceCiphertext* conjugate_out = nullptr;
    GLDeviceCiphertext* imag_out = nullptr;
    bool conjugated_input = false;
};

auto poly_replay_key(const GLDeviceCiphertext& ct, const PolyProgram& p,
    const PolyPartLayout& layout, PolyCacheScope scope, size_t bucket) {
    return std::make_tuple(scope, ct.level, ct.sprout_bits,
        ct.sprout_limb_count, ct.shadow_slots, bucket, ct.scale,
        ct.comps[0]->y_extent(), layout.count, layout.y_extent, layout.real_only,
        layout.conjugate_out != nullptr, layout.imag_out != nullptr, layout.conjugated_input, poly_plan_key(p.plan), p.coefficients, p.tail,
        p.mod1, p.input_logical, p.input_offset,
        p.input_scale, p.body_scale, p.output_scale);
}

using PolyReplayKey = decltype(poly_replay_key(
    std::declval<const GLDeviceCiphertext&>(), std::declval<const PolyProgram&>(),
    std::declval<const PolyPartLayout&>(), PolyCacheScope{}, size_t{}));
using PolyReplayCache = std::map<PolyReplayKey, PolyReplayEntry>;

PolyReplayCache& poly_replay_cache(GLDeviceContext& ctx) {
    auto& slot = ctx.mod1_k1_cache_slot();
    if (!slot) slot = std::make_shared<PolyReplayCache>();
    return *static_cast<PolyReplayCache*>(slot.get());
}

PolyProgram prepare_mod1_program(const GLMod1Parameters& params,
    double output_scaling, const GLRescalePlan& plan);
PolyProgram prepare_cheb_program(const GLDeviceCiphertext& ct, std::span<const double> coefficients,
    const GLRescalePlan& plan);
void evaluate_poly_slice_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
    const PolyProgram& program, bool offset_applied = false, bool defer_final = false);

size_t warm_mod1_k1_drivers(GLDeviceContext& ctx,
                            size_t input_level,
                            const GLRescalePlan& rescale_plan,
                            size_t y_extent,
                            bool prepare_plain = true) {
    size_t high_water = 0;
    const auto include = [&](size_t bytes) {
        high_water = std::max(high_water, bytes);
    };
    for (size_t logical = prepare_plain ? 0 : 1;
         logical < rescale_plan.physical_level_by_logical.size(); ++logical) {
        const size_t level = rescale_plan.physical_level_by_logical[logical];
        const size_t sprout_bits = rescale_plan.sprout_bits_by_logical_level[logical];
        if (level > input_level) continue;
        if (rescale_plan.moddown_before_drop_level != SIZE_MAX && level < rescale_plan.moddown_before_drop_level)
            continue;
        include(gl_device_prepare_keyswitch(ctx, level, sprout_bits, y_extent));
        if (prepare_plain && sprout_bits)
            include(gl_device_prepare_keyswitch(ctx, level, 0, y_extent));
    }
    for (size_t level = rescale_plan.output_physical_level(); level <= input_level; ++level) {
        include(gl_device_rescale_scratch_bytes(ctx, level, y_extent, 6));
    }
    return high_water;
}

void evaluate_poly_parts_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
    const PolyProgram& program, PolyPartLayout layout, PolyCacheScope scope) {
    const bool dual = layout.count == 2;
    const bool fuse_offset = dual && program.mod1 && ct.sprout_limb_count == 0 &&
        ct.level == program.plan.physical_level_by_logical.at(program.input_logical) &&
        program.plan.sprout_bits_by_logical_level.at(program.input_logical) == 0;
    const bool split_out = dual && !layout.real_only && !layout.imag_out;
    GLDeviceCiphertext* const second_out = layout.conjugate_out ? layout.conjugate_out : layout.imag_out;
    const auto final_level = std::find(program.plan.physical_level_by_logical.begin(),
        program.plan.physical_level_by_logical.end(), program.plan.moddown_before_drop_level);
    const size_t final_logical = final_level - program.plan.physical_level_by_logical.begin();
    const bool shared_final = split_out && !second_out && program.mod1 && !program.tail.empty() &&
        final_logical + 1 < program.plan.physical_level_by_logical.size() &&
        program.plan.sprout_bits_by_logical_level[final_logical] == 0 &&
        program.plan.sprout_bits_by_logical_level[final_logical + 1] == 0 &&
        program.plan.physical_level_by_logical[final_logical + 1] - *final_level == 2;
    const bool part_output = split_out && !shared_final;
    const bool full = ct.comps[0]->y_extent() == ctx.n();
    // A slice's parts run as one K = 2 tile instead of two K = 1 programs.
    const bool paired = dual && !layout.real_only && layout.y_extent == 1;
    const size_t rows = ct.comps[0]->y_extent();
    const size_t slice_elems = ctx.phi() * ctx.n();
    if (rows % layout.y_extent) throw std::invalid_argument("cuda_gl polynomial: invalid part layout");
    const size_t bucket = sprout_segment_bucket(ctx, ct);
    auto& cache = poly_replay_cache(ctx);
    const auto key = poly_replay_key(ct, program, layout, scope, bucket);
    auto [found, inserted] = cache.try_emplace(key);
    // Models run many programs once (e.g. a per-head exponential), so a scope keeps the few most recently used.
    static uint64_t uses = 0;
    found->second.last_use = ++uses;
    if (inserted) {
        constexpr size_t kProgramsPerScope = 4;
        for (;;) {
            size_t count = 0;
            auto oldest = cache.end();
            for (auto it = cache.begin(); it != cache.end(); ++it) {
                if (std::get<0>(it->first) != scope) continue;
                ++count;
                if (it != found && (oldest == cache.end() || it->second.last_use < oldest->second.last_use)) oldest = it;
            }
            if (count <= kProgramsPerScope || oldest == cache.end()) break;
            cache.erase(oldest);
        }
    }
    auto& entry = found->second;
    if (second_out)
        *second_out = gl_device_allocate_active_like_at(ctx, ct, entry.ready ? entry.output_metadata.level : ct.level);
    try {
        if (!entry.ready) {
            entry.y_extent = layout.y_extent;
            entry.y_index = gl_device_make_buffer(sizeof(unsigned), cudaStreamPerThread);
            (void)warm_mod1_k1_drivers(ctx, ct.level, program.plan,
                paired ? 2 : entry.y_extent, program.mod1);
            if (dual) {
                (void)gl_device_prepare_automorphism(ctx, ct.level, ct.sprout_bits, GLDeviceContext::SigmaOp::Conjugate, 0,
                    entry.y_extent);
                if (!fuse_offset || full) {
                    entry.conjugated = gl_device_allocate_y_slice_like(ctx, ct, entry.y_extent, ct.sprout_bits == 0);
                    retain_plane_owners(entry.conjugated, entry.graph_plane_owners);
                }
                entry.conjugation_sources = gl_device_make_buffer(ct.comp_count() *
                    (ct.limb_count() + ct.sprout_limb_count) * GLDevicePoly3D::kPartCount * sizeof(int32_t*),
                    cudaStreamPerThread);
            }
            if (paired) {
                initialize_replay_tile(ctx, ct, 2, bucket, entry.pair, entry.input_ptrs[0], entry.graph_plane_owners);
                for (size_t part = 0; part < 2; ++part) {
                    entry.parts[part] = gl_device_y_tile_view(entry.pair, part, 1);
                    entry.input_ptrs[part] = ciphertext_planes(entry.parts[part], entry.parts[part].limb_count(),
                        entry.parts[part].sprout_limb_count);
                }
            } else for (size_t part = 0; part < (layout.real_only ? 1 : layout.count); ++part)
                initialize_replay_tile(ctx, ct, entry.y_extent, bucket,
                    entry.parts[part], entry.input_ptrs[part], entry.graph_plane_owners);
            if (fuse_offset && !full)
                entry.conjugated = gl_device_y_tile_view(entry.parts[0], 0, entry.y_extent);
            entry.input_metadata = entry.parts[0];
        }
        const auto upload_ingress = [&](auto planes) {
            if constexpr (requires { planes[0].y_index; }) for (auto& plane : planes) {
                plane.y_index = static_cast<const unsigned*>(entry.y_index.get());
                plane.slice_elems = slice_elems;
            }
            if (!entry.ready) {
                entry.ingress_count = planes.size();
                entry.ingress = gl_device_make_buffer(planes.size() * sizeof(planes[0]), cudaStreamPerThread);
            }
            upload_replay_table(entry.ingress, planes, entry.ingress_count);
        };
        if (dual) upload_ingress(make_part_ingress(ctx, ct, entry.conjugated, entry.input_ptrs[1], entry.input_ptrs[0], entry.input_metadata,
            fuse_offset ? program.input_offset : 0, program.input_scale, layout.conjugated_input));
        else upload_ingress(make_whole_ingress(ct, entry.input_ptrs[0], entry.input_metadata));
        if (dual)
            upload_replay_table(entry.conjugation_sources, ciphertext_planes(ct, entry.input_metadata.level + 1,
                entry.input_metadata.sprout_limb_count), entry.ingress_count);
        const auto tile_egress = [&] {
            auto planes = gl_device_tile_egress(ctx, ct, entry.parts[0]);
            if (layout.imag_out) {
                const auto imag = gl_device_tile_egress(ctx, *layout.imag_out, entry.parts[1]);
                planes.insert(planes.end(), imag.begin(), imag.end());
            }
            return planes;
        };
        const auto part_egress = [&] {
            auto planes = make_part_egress(ctx, ct, entry.parts[0], entry.parts[1]);
            if (layout.conjugate_out) {
                const auto conj = make_part_egress(ctx, *layout.conjugate_out, entry.parts[0], entry.parts[1], true);
                planes.insert(planes.end(), conj.begin(), conj.end());
            }
            for (auto& plane : planes) {
                plane.y_index = static_cast<const unsigned*>(entry.y_index.get());
                plane.slice_elems = slice_elems;
            }
            return planes;
        };
        if (!entry.ready) {
            const size_t egress_capacity = (entry.ingress_count +
                ct.comp_count() * GLDevicePoly3D::kPartCount * ctx.shadow_count()) * (second_out ? 2 : 1);
            entry.egress = gl_device_make_buffer(egress_capacity *
                (part_output ? sizeof(PartPlane) : sizeof(GLPlaneCopy)), cudaStreamPerThread);
            capture_evalpoly_graph(ctx, entry,
                [&] {
                    if (dual) {
                        gl_device_conjugate_evalxw_tile_replay(ctx, entry.conjugated, ct,
                            static_cast<const int32_t* const*>(entry.conjugation_sources.get()),
                            static_cast<const unsigned*>(entry.y_index.get()),
                            fuse_offset ? static_cast<const GLModDownOutput*>(entry.ingress.get()) : nullptr);
                        if (!fuse_offset) launch_part_copy<true>(entry, slice_elems);
                        std::vector<GLDeviceCiphertext*> sums;
                        for (auto& part : entry.parts) {
                            if (!part.sprout_limb_count) continue;
                            part.sprout_segment_bits = part.active_sprout_segment_bits() + 1;
                            sums.push_back(&part);
                        }
                        gl_device_canonicalize_sprout_eval_xw_inplace(ctx, sums);
                    } else gl_device_copy_tile(static_cast<GLPlaneCopy*>(entry.ingress.get()),
                        entry.ingress_count, slice_elems, entry.y_extent,
                        static_cast<unsigned*>(entry.y_index.get()), true);
                    if (paired) {
                        evaluate_poly_slice_inplace(ctx, entry.pair, program, fuse_offset, shared_final);
                        for (size_t part = 0; part < 2; ++part) entry.parts[part] = gl_device_y_tile_view(entry.pair, part, 1);
                    } else for (size_t part = 0; part < (layout.real_only ? 1 : layout.count); ++part)
                        evaluate_poly_slice_inplace(ctx, entry.parts[part], program, fuse_offset, shared_final);
                    if (shared_final) {
                        gl_device_mul_i_inplace(ctx, entry.parts[1]);
                        gl_device_add_inplace(ctx, entry.parts[0], entry.parts[1]);
                        auto& combined = entry.parts[0];
                        const auto step = next_rational_rescale(program.plan, combined);
                        gl_device_relin_inplace(ctx, combined, &step);
                        combined.relabel(program.output_scale);
                        gl_device_compact_to_active_storage(combined);
                    }
                    const auto& out = entry.parts[0];
                    if (part_output && (out.level != entry.parts[1].level || out.sprout_bits != entry.parts[1].sprout_bits ||
                        out.sprout_limb_count != entry.parts[1].sprout_limb_count ||
                        !scales_close(out.scale, entry.parts[1].scale)))
                        throw std::logic_error("cuda_gl polynomial: part output boundaries diverged");
                    entry.output_metadata = out;
                    entry.egress_count = part_output ? part_egress().size() :
                        tile_egress().size();
                    if (entry.egress_count > egress_capacity)
                        throw std::logic_error("cuda_gl polynomial replay egress exceeds capacity");
                    if (part_output) {
                        launch_part_copy<false>(entry, slice_elems);
                    } else gl_device_copy_tile(static_cast<GLPlaneCopy*>(entry.egress.get()),
                        entry.egress_count, slice_elems, entry.y_extent,
                        static_cast<unsigned*>(entry.y_index.get()), false);
                    launch_mod1_advance_y(static_cast<unsigned*>(entry.y_index.get()),
                        static_cast<unsigned>(entry.y_extent));
                });
            entry.ready = true;
        }
        if (part_output)
            upload_replay_table(entry.egress, part_egress(), entry.egress_count);
        else
            upload_replay_table(entry.egress, tile_egress(), entry.egress_count);
        GL_CUDA_CHECK(cudaMemsetAsync(entry.y_index.get(), 0, sizeof(unsigned), cudaStreamPerThread));
        for (size_t y = 0; y < rows; y += entry.y_extent) {
            entry.graph.launch();
        }
        GL_CUDA_CHECK(cudaGetLastError());
        gl_device_finish_tiles(ct, entry.output_metadata);
        if (second_out) gl_device_finish_tiles(*second_out, entry.output_metadata);
    } catch (const ProgramRegionTooSmall& small) {
        // Every cached program replays into the old region, so all are released.
        cache.clear();
        ctx.release_replay_programs();
        (void)ctx.graph_scratch(small.needed);
        evaluate_poly_parts_inplace(ctx, ct, program, layout, scope);
    } catch (...) {
        cache.erase(found);
        throw;
    }
}

// output_scaling reaches the output through the 2^double_angle squarings, so the coefficients carry its
// 2^double_angle-th root.
PolyProgram prepare_mod1_program(const GLMod1Parameters& params,
    double output_scaling, const GLRescalePlan& plan) {
    validate_poly_plan(plan);
    gl_device_require(std::isfinite(output_scaling) && output_scaling != 0.0, "gl_mod1: invalid output scaling");
    const double factor = std::pow(output_scaling, 1.0 / std::ldexp(1.0, static_cast<int>(params.double_angle)));
    std::vector<double> coefficients = params.chebyshev;
    for (double& coeff : coefficients) coeff *= factor;
    const size_t degree = trim_polynomial_degree(coefficients, "gl_mod1");
    coefficients.resize(degree + 1);
    PolyProgram p{std::move(coefficients), plan};
    gl_device_require(params.level_q <= plan.logical_depth(), "cuda_gl Mod1: invalid input level");
    p.even = true;
    p.mod1 = true;
    p.input_logical = params.level_q;
    p.input_scale = p.output_scale = std::exp2(static_cast<long double>(params.log_scale));
    p.input_offset = params.cosine_offset;
    const size_t depth = std::bit_width(degree);
    const auto sprouts = plan.sprout_bits_by_logical_level.begin();
    p.grafted = std::any_of(sprouts + p.input_logical - (depth + params.double_angle),
                            sprouts + p.input_logical + 1, [](uint8_t b) { return b; });
    // Planned backwards from the output: squaring at s then rescaling by q gives s^2 / q.
    const size_t double_angle = params.double_angle, polynomial_output_level = p.input_logical - depth;
    gl_device_require(p.input_logical >= depth + double_angle, "gl_mod1: insufficient level for Mod1 depth");
    std::vector<double> scales(double_angle, static_cast<double>(p.input_scale));
    double target_scale = static_cast<double>(p.input_scale);
    for (size_t i = double_angle; i-- > 0;) {
        gl_device_require(polynomial_output_level >= i && polynomial_output_level - i < plan.divisors.size(),
                          "gl_mod1: invalid double-angle scale schedule");
        target_scale = std::sqrt(target_scale * static_cast<double>(plan.divisors[polynomial_output_level - i]));
        if (i > 0) scales[i - 1] = target_scale;
    }
    p.body_scale = target_scale;
    // -sqrt2pi^(2^(i+1)) after squaring i.
    double constant = params.sqrt2pi * factor;
    for (size_t i = 0; i < double_angle; ++i) {
        constant *= constant;
        if (!std::isfinite(-constant) || !std::isfinite(scales[i]) || scales[i] <= 0)
            throw std::invalid_argument("cuda_gl Mod1: invalid square-affine tail");
        p.tail.push_back({-constant, scales[i]});
    }
    return p;
}

PolyProgram prepare_cheb_program(const GLDeviceCiphertext& ct, std::span<const double> coefficients,
    const GLRescalePlan& plan) {
    validate_poly_plan(plan);
    PolyProgram p{{coefficients.begin(), coefficients.end()}, plan};
    p.input_logical = p.plan.logical_depth();
    // The front trims the series and checks it is finite.
    const size_t degree = p.coefficients.size() - 1;
    if (ct.level != p.plan.input_physical_level() || ct.sprout_bits != p.plan.sprout_bits_by_logical_level.back())
        throw std::invalid_argument("cuda_gl EvalCheb: invalid input boundary");
    p.input_scale = p.body_scale = p.output_scale = ct.logical_scale;
    if (!std::isfinite(ct.scale) || ct.scale <= 0 ||
        !std::isfinite(p.input_scale) || p.input_scale <= 0)
        throw std::invalid_argument("cuda_gl EvalCheb: invalid input scale");
    if (p.input_logical < size_t(std::bit_width(degree)))
        throw std::invalid_argument("cuda_gl EvalCheb: insufficient logical levels");
    p.even = degree >= 2 && !(degree & 1U) &&
        polynomial_is_even(
            std::span<const double>(p.coefficients));
    return p;
}

void evaluate_poly_slice_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
    const PolyProgram& p, bool offset_applied, bool defer_final) {
    gl_device_require(!ct.comps.empty() && ct.comps[0] != nullptr && valid_tile_extent(ctx.n(), ct.comps[0]->y_extent()),
        "cuda_gl polynomial: invalid tile graph extent");
    PolyOps ops{ctx, p.plan, p.mod1 && !p.grafted};
    if (ct.comp_count() != 2 || ct.level < ops.physical(p.input_logical))
        throw std::invalid_argument("cuda_gl polynomial: invalid input boundary");
    if (ct.level != ops.physical(p.input_logical) || ct.sprout_bits != ops.sprout_bits(p.input_logical))
        ops.drop_to_level_inplace(ct, p.input_logical);
    if (p.mod1) ct.scale = p.input_scale;
    ct.logical_scale = p.input_scale;
    ct.exact_scale = GLExactScale{};
    if (p.input_offset != 0 && !offset_applied)
        gl_device_add_real_constant_eval_xw_inplace(ctx, ct, p.input_offset, ct.scale);
    auto out = p.even ? evaluate_even_composed_preconditioned_owned(ops, std::move(ct), p.coefficients, p.body_scale)
                      : evaluate_preconditioned_owned(ops, std::move(ct), p.coefficients, p.body_scale);
    for (size_t t = 0; t < p.tail.size(); ++t) {
        const auto& [constant, target_scale] = p.tail[t];
        gl_device_prepare_square_rescale(ctx, out, poly_scale(out));
        if (defer_final && t + 1 == p.tail.size()) {
            gl_device_mult_inplace(ctx, out, out);
            gl_device_multiply_integer_scalar_eval_xw_inplace(ctx, out, 2, out.scale);
            gl_device_add_real_constant_eval_xw_inplace(ctx, out, constant, out.scale);
            ct = std::move(out);
            return;
        }
        ops.fused_product_affine_rescale_inplace(out, out, true, nullptr, 0, constant, out.scale * out.scale, 2);
        ops.set_scale(out, target_scale);
    }
    ops.set_scale(out, p.output_scale);
    if (scales_close(out.scale, p.output_scale))
        out.scale = p.output_scale;
    out.logical_scale = 0;
    gl_device_compact_to_active_storage(out);
    ct = std::move(out);
}

}  // namespace

size_t gl_device_mod1_tile_workspace_bytes(GLDeviceContext& ctx, size_t input_level,
                                           const GLRescalePlan& rescale_plan) {
    return warm_mod1_k1_drivers(ctx, input_level, rescale_plan, GLDeviceContext::bootstrap_mod1_extent());
}

void gl_device_eval_cheb_xw_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, std::span<const double> coefficients,
    const GLRescalePlan& rescale_plan, bool parts, GLDeviceCiphertext* conjugate) {
    gl_device_require_state(ct, GLDomain::EvalXW, GLMessageEncodingState::xw(), "cuda_gl EvalCheb");
    gl_device_require(ciphertext_extent(ct) && sprout_boundary(ct),
        "cuda_gl eval_cheb: unsupported two-component EvalXW input");
    const size_t input_y_extent = ct.comps[0]->y_extent();
    gl_device_require(input_y_extent == ctx.n() || valid_tile_extent(ctx.n(), input_y_extent),
        "cuda_gl eval_cheb: input must be a power-of-two tile K or full K=n");
    const PolyProgram program = prepare_cheb_program(ct, coefficients, rescale_plan);
    const size_t input_logical = rescale_plan.logical_depth();
    if (input_logical != 0 && ct.sprout_bits == 0 &&
        std::any_of(rescale_plan.sprout_bits_by_logical_level.begin(),
                    rescale_plan.sprout_bits_by_logical_level.end(), [](uint8_t a) { return a != 0; }) &&
        ct.shadow_slots == 0) {
        gl_device_ensure_sprout_storage(ctx, ct);
    }
    const bool tile = input_y_extent != ctx.n();
    gl_device_require((!parts || !tile) && (parts || !conjugate), "cuda_gl eval_cheb: parts need a full input");
    if (parts) {
        const size_t k = GLDeviceContext::kMod1SliceExtent;
        evaluate_poly_parts_inplace(ctx, ct, program, {2, k, false, conjugate},
            PolyCacheScope::Application);
        return;
    }
    const size_t y_extent = tile ? input_y_extent : GLDeviceContext::kMod1SliceExtent;
    evaluate_poly_parts_inplace(ctx, ct, program, {1, y_extent}, PolyCacheScope::Application);
}

GLDeviceCiphertext gl_device_row_sum_eval_xw(GLDeviceContext& ctx,
                                      const GLDeviceCiphertext& full) {
    gl_device_require(sprout_boundary(full) && ciphertext_extent(full, full.comp_count()) == ctx.n(),
        "cuda_gl Softmax: full-Y reduction needs a consistent ciphertext");
    GLDeviceCiphertext sum = gl_device_allocate_y_slice_like(ctx, full, 1);
    if (sum.sprout_limb_count != 0) {
        sum.sprout_segment_bits =
            full.active_sprout_segment_bits() + std::log2(
                static_cast<double>(ctx.n()));
        gl_device_require_sprout_capacity(
            ctx, sum.sprout_segment_bits, "cuda_gl Softmax Y reduction");
    }

    std::vector<GLFullYReducePlane> planes;
    planes.reserve(2 * (full.limb_count() + full.sprout_limb_count) *
                   GLDevicePoly3D::kPartCount);
    for_each_ciphertext_plane_pair(full, sum, full.limb_count(),
        full.sprout_limb_count,
        [&](size_t, GLCiphertextPlaneKind kind, size_t index, size_t,
            const int32_t* src, int32_t* dst) {
            const size_t limb = gl_device_table_limb(ctx, kind, index);
            const auto& c = ctx.tables().smod(limb);
            planes.push_back({src, dst, c.q, c.q_inv, c.r2});
        });
    gl_device_for_each_batch<GLFullYReducePlane, kGlEvalpolyMaxPlanes>(planes, [&](auto& batch, int take) {
        launch_reduce_full_y(batch, take, ctx.n() * ctx.phi(), ctx.n());
    });
    sum.inherit_state(full);
    return sum;
}

void gl_device_affine_broadcast_k1_eval_xw_inplace(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& full,
    bool add,
    const GLDeviceCiphertext& scalar_k1,
    int sign) {
    gl_device_require(sign == 1 || (add && sign == -1), "cuda_gl K1 affine broadcast: invalid sign");
    const std::int64_t full_scalar = add ? 1 : 0, scalar_k1_scalar = sign;
    gl_device_require_state(
        full, GLDomain::EvalXW, GLMessageEncodingState::xw(),
        "gl_device_affine_broadcast_k1_eval_xw_inplace");
    gl_device_require_state(
        scalar_k1, GLDomain::EvalXW, GLMessageEncodingState::xw(),
        "gl_device_affine_broadcast_k1_eval_xw_inplace");
    gl_device_require(ciphertext_extent(full) == ctx.n() && ciphertext_extent(scalar_k1) == 1 &&
        full.level == scalar_k1.level && full.sprout_bits == scalar_k1.sprout_bits &&
        full.sprout_limb_count == scalar_k1.sprout_limb_count && full.side_limb_count == 0 &&
        scalar_k1.side_limb_count == 0 &&
        scales_close(full.scale, scalar_k1.scale, 0x1p-30L),
        "cuda_gl K1 affine broadcast: incompatible operands");

    double result_segment_bits = 0.0;
    if (full.sprout_limb_count != 0) {
        bool has_term = false;
        const auto include_scaled = [&](const GLDeviceCiphertext& source,
                                        std::int64_t scalar) {
            const size_t scalar_bits = sprout_low_magnitude_bits(
                static_cast<std::uint64_t>(scalar), full.sprout_bits);
            if (scalar_bits == 0) return;
            const double term_bits =
                source.active_sprout_segment_bits() + scalar_bits;
            result_segment_bits = has_term
                ? gl_device_sprout_sum_segment_bits(
                      result_segment_bits, term_bits)
                : term_bits;
            has_term = true;
        };
        include_scaled(full, full_scalar);
        include_scaled(scalar_k1, scalar_k1_scalar);
        if (!has_term) {
            result_segment_bits = static_cast<double>(full.sprout_bits);
        }
        gl_device_require_sprout_capacity(
            ctx, result_segment_bits,
            "cuda_gl K1 affine broadcast");
    }
    const bool copy_folded = full_scalar == 0 && scalar_k1_scalar == 1 &&
        (!scalar_k1.sprout_limb_count || scalar_k1.active_sprout_segment_bits() <= scalar_k1.sprout_bits);
    std::vector<GLLinearPlane> planes;
    for_each_ciphertext_plane_pair(scalar_k1, full, full.limb_count(),
        full.sprout_limb_count,
        [&](size_t, GLCiphertextPlaneKind kind, size_t index, size_t,
            const int32_t* src, int32_t* dst) {
            planes.push_back(gl_linear_plane(dst, src, 0, ctx.tables().smod(gl_device_table_limb(ctx, kind, index)), add));
        });
    launch_add(planes, full.comps[0]->plane_elems(), sign < 0, gl_broadcast(3, ctx.n(), ctx.phi()));
    if (full.sprout_limb_count != 0)
        full.sprout_segment_bits = copy_folded ? full.sprout_bits : result_segment_bits;
    full.logical_scale = 0.0L;
    full.exact_scale = GLExactScale{};
    gl_device_canonicalize_sprout_eval_xw_inplace(ctx, full);
}

GLDeviceCiphertext gl_device_broadcast_k1_eval_xw(
    GLDeviceContext& ctx, const GLDeviceCiphertext& scalar_k1) {
    std::optional<GLDeviceCiphertext> folded;
    if (scalar_k1.sprout_limb_count && scalar_k1.active_sprout_segment_bits() > scalar_k1.sprout_bits) {
        folded.emplace(gl_device_clone(ctx, scalar_k1));
        gl_device_canonicalize_sprout_eval_xw_inplace(ctx, *folded);
    }
    const auto& source = folded ? *folded : scalar_k1;
    GLCiphertextMetadata metadata = source;
    metadata.shadow_slots = std::max(scalar_k1.shadow_slots, ctx.shadow_count());
    auto out = gl_device_allocate_ciphertext(ctx, metadata, 2, ctx.n());
    gl_device_affine_broadcast_k1_eval_xw_inplace(ctx, out, false, source, 1);
    return out;
}

GLDeviceCiphertext gl_device_copy_y_tile(GLDeviceContext& ctx, const GLDeviceCiphertext& src, size_t y, bool to_full) {
    if (y >= ctx.n() || src.side_limb_count != 0 || ciphertext_extent(src) != (to_full ? 1 : ctx.n()))
        throw std::invalid_argument("cuda_gl Y tile copy: invalid input extent or Y index");

    const size_t shadow_slots = to_full
        ? std::max(src.shadow_slots, ctx.shadow_count())
        : src.shadow_slots;
    gl_device_require(!(src.sprout_limb_count > shadow_slots), "cuda_gl Y tile copy: inconsistent sprout metadata");

    GLCiphertextMetadata metadata = src;
    metadata.shadow_slots = shadow_slots;
    auto out = gl_device_allocate_ciphertext(ctx, metadata, 2, to_full ? ctx.n() : 1);
    const size_t slice_elems = ctx.n() * ctx.phi();
    const size_t offset = y * slice_elems;
    std::vector<int32_t*> zero_planes;
    std::vector<GLPlaneCopy> copies;
    for_each_ciphertext_plane(out, out.limb_count(), shadow_slots,
        [&](size_t c, GLCiphertextPlaneKind kind, size_t index, size_t part, int32_t* dst) {
            const bool live = !(kind == GLCiphertextPlaneKind::Shadow && index >= src.sprout_limb_count);
            if (!live || to_full) zero_planes.push_back(dst);
            if (live) copies.push_back({dst + (to_full ? offset : 0),
                ciphertext_plane(src, c, kind, index, part) + (to_full ? 0 : offset)});
        });
    gl_device_zero_planes(zero_planes, slice_elems * (to_full ? ctx.n() : 1));
    gl_device_copy_planes(copies, slice_elems);
    out.inherit_state(src);
    return out;
}

void gl_device_mod1_evaluate_complex_k1_eval_xw_inplace(
    GLDeviceContext& ctx, GLDeviceCiphertext& ct,
    const GLMod1Parameters& params, double output_scaling,
    const GLRescalePlan& rescale_plan, bool real_only, GLDeviceCiphertext* imag_out, bool conjugated_input) {
    gl_device_require(ciphertext_extent(ct), "cuda_gl complex Mod1: expected two components");
    const size_t source_y_extent = ct.comps[0]->y_extent();
    const bool tile_source = source_y_extent != ctx.n();
    if (ct.side_limb_count != 0 || (source_y_extent != ctx.n() && source_y_extent != 1))
        throw std::invalid_argument("cuda_gl complex Mod1: unsupported input shape");
    const size_t active_extent = tile_source ? 1 : GLDeviceContext::bootstrap_mod1_extent();
    const PolyProgram program = prepare_mod1_program(params, output_scaling, rescale_plan);
    gl_device_compact_to_active_storage(ct);
    if (program.grafted)
        for (GLDeviceCiphertext* out : {&ct, imag_out}) if (out && !out->comps.empty()) gl_device_ensure_sprout_storage(ctx, *out);
    evaluate_poly_parts_inplace(ctx, ct, program,
        {2, active_extent, real_only, nullptr, imag_out, conjugated_input},
        PolyCacheScope::Bootstrap);
}

}  // namespace cuda_gl
