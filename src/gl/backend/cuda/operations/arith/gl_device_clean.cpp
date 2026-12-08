// Noise cleaning and sanitization of bit-valued K = 1 slices: deterministic bounds in long double, exact integer
// weights.
#include "operations/arith/gl_device_clean.hpp"

#include "gl/context/gl_context.hpp"
#include "gl/encoding/gl_encoding.hpp"
#include "math/elementwise/gl_elementwise.hpp"
#include "operations/arith/gl_device_sanitize_kernel.hpp"
#include "operations/arith/gl_device_scalar_internal.hpp"
#include "operations/arith/gl_device_transform_internal.hpp"
#include "operations/core/gl_device_ciphertext_shape.hpp"

#include <gmp.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace cuda_gl {
namespace {

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("gl_device_clean: " + message); }

// |e0|, |e1| <= 21; v has at most 1536 nonzero parts (Chernoff tail below 2^-147).
constexpr long double kSampleErrorBound = 21, kSparseWeightBound = 1536;

// The slice ring Z[i][X, W] / (X^n - i, Phi_p(W)) and the context's switching and rounding, as bounds.
struct Bounds {
    long double coefficients;
    long double embedding;  // |sigma(a)|_inf <= embedding |a|_inf
    long double inverse;  // |a|_inf <= inverse |sigma(a)|_inf
    long double division;
    long double division_coefficient;
    long double zero;
    std::vector<long double> q, switching, prefix, decryptable;
    size_t p_count;
};

Bounds bounds_of(GLDeviceContext& ctx) {
    const GLParams& params = ctx.params();
    const long double n = params.getN(), phi = params.getPhi(), p = params.getP();
    const long double h = params.getDenseSecretKeyHammingWeight();
    // Key errors: the sampler's support, |e| <= 39 at sigma 3.19.
    const long double key_error = std::ceil(kGlGaussianTail * params.getNoiseStddev());
    // Each nonzero part meets each output part at most twice (directly and through the Phi_p fold).
    constexpr long double fold = 2;
    Bounds b{.coefficients = 2 * n * phi,
             .embedding = n * phi * std::sqrt(2.0L),
             .inverse = 2 * (p - 1) / p,
             .division = n * phi * std::sqrt(2.0L) / 2 * (1 + h),
             .division_coefficient = 0.5L + fold * 0.5L * h,
             .zero = kSampleErrorBound * (1 + fold * h) + fold * kSparseWeightBound * key_error,
             .p_count = ctx.p_moduli().size()};
    long double big_p = 1;
    for (const uint64_t prime : ctx.p_moduli()) big_p *= prime;
    for (size_t level = 0; level <= ctx.max_level(); ++level) {
        b.q.push_back(static_cast<long double>(ctx.q_moduli()[level]));
        b.prefix.push_back(b.q.back() * (level ? b.prefix.back() : 1));
        const long double below = level ? b.decryptable.back() : 1;
        b.decryptable.push_back(below * b.q.back() < 0x1p128L ? below * b.q.back() : below);
        // Centered ModUp digits |d| <= (l + 1) / 2 Q_digit times the key error, over P, plus ModDown's (|P| + 1) / 2.
        long double key = 0;
        for (const auto& digit : gl_hybrid_gadget_digits(params, level + 1)) {
            long double product = 1;
            for (const uint32_t i : digit) product *= ctx.q_moduli()[i];
            key += (digit.size() + 1) / 2.0L * product * fold * b.coefficients * key_error / big_p;
        }
        b.switching.push_back(b.embedding * (key + (b.p_count + 1) / 2.0L * (1 + fold * h)));
    }
    return b;
}

// Worst normalized error of x^2 (3 - 2x) (order 1) or x^3 (10 - 15x + 6x^2) (order 2) at x = b + h, |h| <= B.
long double step_error(int order, long double B, long double D, long double E) {
    const long double eu = E / (D * D), B2 = B * B;
    if (order == 1) return (B2 + eu) * (3 + 2 * B) + eu / D;
    long double worst = 0;
    for (const int bit : {0, 1}) {
        const long double ev = eu * (bit + B) + eu / D, ep = 6 * eu;
        const long double p = bit ? 1 + 3 * B + 6 * B2 : 10 + 15 * B + 6 * B2;
        worst = std::max(worst, std::pow(bit + B, 3.0L) * ep + p * ev + ev * ep);
    }
    return B2 * B * (10 + 15 * B + 6 * B2) + worst + eu / (D * D * D);
}

int switches(int order) { return order == 1 ? 2 : 3; }

long double product(const Bounds& b, size_t first, size_t last) {
    return b.prefix[last] / (first ? b.prefix[first - 1] : 1);
}

// log2 sigma of the flood at statistical distance 2^-sd_bits; |g| <= 16 sigma may neither wrap nor break rounding.
unsigned flood_log_sigma(const Bounds& b, size_t level, size_t output, long double scale, long double clean,
                         size_t sd_bits) {
    const long double total = clean + b.zero;
    const long double s = std::ceil(std::log2(b.coefficients * total * std::sqrt(M_PI / 2)) + static_cast<long double>(sd_bits));
    const long double flood = std::ldexp(16.0L, static_cast<int>(s));
    const long double d = level > output ? product(b, output + 1, level) : 1;
    const long double rounding = level > output ? 1 + 0x1p-27L : 0;
    if (s > kGlSanitizeMaxLogSigma || b.inverse * scale + total + flood >= b.prefix[level] / 2 ||
        b.inverse * scale / d + (total + flood) / d + rounding * b.division_coefficient >= b.decryptable[output] / 2 ||
        b.embedding * (total + flood) / scale + rounding * b.division * d / scale >= 0.5L)
        return 0;
    return static_cast<unsigned>(s);
}

struct Step {
    int order;
    size_t drops;
    int log_factor = 0;  // the step's scale times 2^log_factor before its rescale
};
struct Plan {
    std::vector<Step> steps;
    int log_factor = 0;
    size_t output_drops = 0;
    size_t level = 0;
    long double cost = std::numeric_limits<long double>::infinity(), clean = 0;
};

// The cheapest composition of up to four steps that lands sanitizable on output_level. Any multiple of a step's scale
// keeps its weights integral; an intermediate step scales by up to 2^8 before its rescale, since a larger next scale
// shrinks the rescale's rounding error, which whole-prime drops alone cannot always place.
Plan select(const Bounds& b, size_t level, long double D0, long double B0, size_t output_level, size_t output,
            size_t sd_bits) {
    Plan best;
    std::vector<Step> steps;
    const auto fits = [&](long double S, long double eps, long double rounding, size_t L) {
        return b.inverse * S * (1 + eps) + rounding < product(b, 0, L) / 2;
    };
    const auto final_step = [&](int order, long double B, long double D, size_t L, long double cost) {
        const long double eps = step_error(order, B, D, b.switching[L]), S = std::pow(D, 2.0L * order + 1);
        for (size_t fd = 0; fd + output_level <= L && cost < best.cost; ++fd) {
            const long double d = fd ? product(b, L - fd + 1, L) : 1;
            const long double decodable =
                b.decryptable[output] * (output_level > output ? product(b, output + 1, output_level) : 1);
            const long double room =
                std::min(product(b, 0, L) / (2 * b.inverse * S * (1 + eps)), decodable * d / (2 * b.inverse * S));
            for (int j = std::min(60, static_cast<int>(std::floor(std::log2(room)))); j >= 0; --j) {
                const long double scale = std::ldexp(S, j) / d;
                if (2 * b.embedding * b.zero >= scale) break;
                const long double clean =
                    0.5L + b.inverse * scale * eps + (fd ? b.division_coefficient * (1 + 0x1p-27L) : 0);
                if (fits(std::ldexp(S, j), eps, d * b.division_coefficient, L) &&
                    flood_log_sigma(b, output_level, output, scale, clean, sd_bits)) {
                    steps.push_back({order, 0});
                    best = {steps, j, fd, output_level, cost, clean};
                    steps.pop_back();
                    break;
                }
            }
        }
    };
    const auto search = [&](auto&& self, long double B, long double D, size_t L, long double cost) -> void {
        for (const int order : {1, 2}) {
            const long double step_cost = cost + switches(order) * (L + 1 + b.p_count);
            final_step(order, B, D, L, step_cost);
            if (steps.size() == 3) continue;
            const long double eps = step_error(order, B, D, b.switching[L]);
            for (int factor = 0; factor <= 8; ++factor)
            for (size_t drops = 0; drops <= 7 && drops <= L; ++drops) {
                const long double S = std::ldexp(std::pow(D, 2.0L * order + 1), factor);
                const long double d = drops ? product(b, L - drops + 1, L) : 1;
                long double rho = 0;
                for (size_t i = 0; i < drops; ++i) rho = rho / b.q[L - i] + b.division;
                const long double next = std::round(S / d);
                if (!fits(S, eps, d * rho, L) || next < 0x1p20L) continue;
                const long double bound = S * eps / (d * next) + 0.5L / next + rho / next;
                if (bound >= 0.25L) continue;
                steps.push_back({order, drops, factor});
                self(self, bound, next, L - drops, step_cost);
                steps.pop_back();
            }
        }
    };
    search(search, B0, D0, level, 0);
    return best;
}

uint32_t residue(mpz_srcptr w, uint32_t q) { return static_cast<uint32_t>(mpz_fdiv_ui(w, q)); }

GLDeviceCiphertext linear(GLDeviceContext& ctx, std::span<const GLDeviceCiphertext* const> src, std::span<const mpz_srcptr> w,
                          mpz_srcptr c, long double scale) {
    GLCiphertextMetadata m;
    m.level = src[0]->level;
    m.scale = scale;
    m.inherit_state(*src[0]);
    GLDeviceCiphertext out = gl_device_allocate_ciphertext(ctx, m, 2, 1);
    std::vector<GLLinearPlane> planes;
    for (size_t comp = 0; comp < 2; ++comp)
        for (size_t l = 0; l <= m.level; ++l)
            for (size_t part = 0; part < 2; ++part) {
                const GLSModConst& sm = ctx.tables().smod(l);
                GLLinearPlane p{.dst = out.comps[comp]->plane(l, part)};
                p.coeff.q = sm.q;
                p.coeff.q_inv = sm.q_inv;
                p.coeff.terms = static_cast<uint8_t>(src.size());
                for (size_t t = 0; t < src.size(); ++t) {
                    p.src[t] = src[t]->comps[comp]->plane(l, part);
                    p.coeff.scalar[t] = scalar_to_mont(ctx, l, residue(w[t], sm.q));
                }
                p.coeff.constant = comp == 0 ? scalar_to_mont(ctx, l, residue(c, sm.q)) : 0;
                planes.push_back(p);
            }
    launch_linear(planes, out.comps[0]->plane_elems(), false);
    return out;
}

void product(GLDeviceContext& ctx, GLDeviceCiphertext& lhs, const GLDeviceCiphertext& rhs) {
    gl_device_mult_inplace(ctx, lhs, rhs);
    gl_device_relin_inplace(ctx, lhs);
}

long double to_long_double(mpz_srcptr z) {
    long exponent = 0;
    const double mantissa = mpz_get_d_2exp(&exponent, z);
    return std::ldexp(static_cast<long double>(mantissa), static_cast<int>(exponent));
}

}  // namespace

double gl_device_clean_bits(GLDeviceContext& ctx, GLDeviceCiphertext& ct, double input_bound, size_t output_level,
                            size_t sd_bits) {
    if (ct.comp_count() != 2 || ct.sprout_bits || ct.sprout_limb_count || ct.side_limb_count ||
        ct.comps[0]->y_extent() != 1 || ct.domain != GLDomain::EvalXW)
        fail("cleaning takes a two-component EvalXW slice without a sprout");
    const Bounds b = bounds_of(ctx);
    mpz_t D, S, d, w0, w1, c;
    mpz_inits(D, S, d, w0, w1, c, nullptr);
    mpz_set_ui(D, static_cast<unsigned long>(std::llround(ct.scale)));
    const long double D0 = to_long_double(D);
    static std::map<std::tuple<uint64_t, size_t, long double, double, size_t, size_t>, Plan> plans;
    const double B0 = input_bound + static_cast<double>(std::abs(ct.scale - D0) / D0);
    const auto key = std::tuple{ctx.q_moduli()[ct.level], ct.level, D0, B0, output_level, sd_bits};
    auto found = plans.find(key);
    if (found == plans.end()) {
        Plan plan;
        for (size_t at = output_level; at <= std::min(ct.level, kGlSanitizeMaxLimbs - 1) && plan.steps.empty(); ++at)
            plan = select(b, ct.level, D0, B0, at, output_level, sd_bits);
        if (plan.steps.empty()) fail("no cleaning composition meets the sanitization target from this level and bound");
        found = plans.emplace(key, std::move(plan)).first;
    }
    const Plan& plan = found->second;
    for (size_t i = 0; i < plan.steps.size(); ++i) {
        const int order = plan.steps[i].order;
        const long double label = to_long_double(D);
        ct.relabel(label);
        GLDeviceCiphertext u = gl_device_clone(ctx, ct);
        product(ctx, u, u);
        if (order == 1) {  // x^2 (3 - 2x): P = 3D - 2 ct at D
            mpz_set_si(w0, -2);
            mpz_mul_ui(c, D, 3);
            const GLDeviceCiphertext* src[] = {&ct};
            const mpz_srcptr w[] = {w0};
            product(ctx, u, linear(ctx, src, w, c, label));
            ct = std::move(u);
        } else {  // x^3 (10 - 15x + 6x^2): P = 10 D^2 - 15 D ct + 6 U at D^2
            GLDeviceCiphertext v = gl_device_clone(ctx, u);
            product(ctx, v, ct);
            mpz_mul_si(w0, D, -15);
            mpz_set_ui(w1, 6);
            mpz_mul(c, D, D);
            mpz_mul_ui(c, c, 10);
            const GLDeviceCiphertext* src[] = {&ct, &u};
            const mpz_srcptr w[] = {w0, w1};
            product(ctx, v, linear(ctx, src, w, c, label * label));
            ct = std::move(v);
        }
        mpz_pow_ui(S, D, 2 * order + 1);
        const bool last = i + 1 == plan.steps.size();
        const size_t drops = last ? plan.output_drops : plan.steps[i].drops;
        if (!last && plan.steps[i].log_factor) {
            mpz_mul_2exp(S, S, plan.steps[i].log_factor);
            gl_device_multiply_integer_scalar_eval_xw_inplace(ctx, ct, uint64_t{1} << plan.steps[i].log_factor, ct.scale);
        }
        if (last && plan.log_factor) {
            mpz_mul_2exp(S, S, plan.log_factor);
            gl_device_multiply_integer_scalar_eval_xw_inplace(ctx, ct, uint64_t{1} << plan.log_factor, ct.scale);
        }
        mpz_set_ui(d, 1);
        for (size_t k = 0; k < drops; ++k) mpz_mul_ui(d, d, ctx.q_moduli()[ct.level - k]);
        if (drops) gl_device_rescale_inplace(ctx, ct, {ct.level - drops, ct.sprout_bits});
        mpz_fdiv_q_2exp(c, d, 1);
        mpz_add(D, S, c);
        mpz_fdiv_q(D, D, d);
        if (last) ct.relabel(to_long_double(S) / to_long_double(d));
    }
    gl_device_drop_to_level_inplace(ct, plan.level);
    mpz_clears(D, S, d, w0, w1, c, nullptr);
    return static_cast<double>(plan.clean);
}

void gl_device_sanitize(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLDeviceCiphertext& public_key,
                        const uint32_t (&seed)[8], uint64_t nonce, double coefficient_bound, size_t sd_bits,
                        size_t output_level) {
    if (ct.comp_count() != 2 || ct.sprout_bits || ct.sprout_limb_count || ct.comps[0]->y_extent() != 1 ||
        ct.domain != GLDomain::EvalXW || public_key.level < ct.level || ct.level >= kGlSanitizeMaxLimbs ||
        ct.level < output_level)
        fail("sanitization takes a cleaned slice at or below the public key's level, above its output");
    const Bounds b = bounds_of(ctx);
    const unsigned log_sigma = flood_log_sigma(b, ct.level, output_level, ct.scale, coefficient_bound, sd_bits);
    if (!log_sigma) fail("the flooding noise for this bound would break exact rounding at this level and scale");
    GLCiphertextMetadata m;
    m.level = ct.level;
    m.scale = ct.scale;
    m.set_state(GLDomain::Coeff, ct.message_state);
    GLDeviceCiphertext t = gl_device_allocate_ciphertext(ctx, m, 4, 1);
    GLSanitizeArgs args{.nonce = nonce, .log_sigma = log_sigma, .limbs = static_cast<uint32_t>(ct.level + 1)};
    std::copy(seed, seed + 8, args.seed);
    for (size_t l = 0; l <= ct.level; ++l) {
        GLSanitizeLimb& limb = args.limb[l];
        limb.q = static_cast<uint32_t>(ctx.q_moduli()[l]);
        limb.i_root = static_cast<uint32_t>(ctx.host().bases.q.splits[l].i_root);
        for (size_t comp = 0; comp < 3; ++comp)
            for (size_t part = 0; part < 2; ++part) limb.planes[comp][part] = t.comps[comp]->plane(l, part);
    }
    gl_device_launch_sanitize_sample(args, ctx.n() * ctx.phi());
    for (const auto axis : {GLAxis::W, GLAxis::X})
        for (size_t comp = 0; comp < 3; ++comp) gl_device_transform_poly(ctx, t, axis, GLNTTDirection::kForward, comp);
    // ct += (v b_pk + e0 + g, v a_pk + e1).
    std::vector<GLPointwiseMulPlane> products;
    std::vector<GLLinearPlane> sums;
    for (size_t l = 0; l <= ct.level; ++l)
        for (size_t part = 0; part < 2; ++part) {
            const GLSModConst& sm = ctx.tables().smod(l);
            products.push_back({t.comps[0]->plane(l, part), t.comps[3]->plane(l, part),
                                public_key.comps[0]->plane(l, part), public_key.comps[1]->plane(l, part),
                                t.comps[0]->plane(l, part), sm});
            for (const auto [comp, a, b] : {std::array<size_t, 3>{0, 0, 1}, std::array<size_t, 3>{1, 3, 2}}) {
                GLLinearPlane p{.dst = ct.comps[comp]->plane(l, part)};
                p.src[0] = ct.comps[comp]->plane(l, part);
                p.src[1] = t.comps[a]->plane(l, part);
                p.src[2] = t.comps[b]->plane(l, part);
                p.coeff = {{sm.one_mont, sm.one_mont, sm.one_mont}, 0, sm.q, sm.q_inv, 3};
                sums.push_back(p);
            }
        }
    launch_pointwise_mul(products, ct.comps[0]->plane_elems());
    launch_linear(sums, ct.comps[0]->plane_elems(), false);
    // A public division of both components onto the decryptor's level keeps the statistical distance.
    if (const size_t drops = ct.level - output_level) {
        const long double d = product(b, output_level + 1, ct.level);
        const long double scale = ct.scale / d;
        gl_device_rescale_inplace(ctx, ct, {output_level, ct.sprout_bits});
        ct.relabel(scale);
    }
}

}  // namespace cuda_gl
