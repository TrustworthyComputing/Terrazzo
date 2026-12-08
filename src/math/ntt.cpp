#include "math/ntt.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "math/fft.hpp"
#include "math/modarith.hpp"
#include "util/throw_if.hpp"

namespace {

constexpr size_t kMaxRows = 1024;
constexpr size_t kYChunk = 256;

uint64_t find_sqrt_minus_one_mod_q(uint64_t q) {
    throw_if((q & 3ULL) != 1ULL, "GL split representation requires q == 1 mod 4");
    for (uint64_t candidate = 2; candidate < q; ++candidate)
        if (powmod(candidate, (q - 1) >> 1, q) == q - 1) return powmod(candidate, (q - 1) >> 2, q);
    throw std::runtime_error("Failed to find sqrt(-1) modulo q");
}

uint64_t find_primitive_4n_root_mod_q(uint64_t q, size_t n, uint64_t i_root) {
    const uint64_t exponent = (q - 1) / (4ULL * static_cast<uint64_t>(n));
    for (uint64_t candidate = 2; candidate < q; ++candidate) {
        const uint64_t root = powmod(candidate, exponent, q), root_n = powmod(root, static_cast<uint64_t>(n), q);
        if (root_n == i_root || root_n == q - i_root) return root;
    }
    throw std::runtime_error("Failed to find primitive 4n-th root modulo q");
}

GLCyclicNTT make_cyclic_ntt(size_t N, uint64_t q, uint64_t w, uint64_t twist = 1) {
    throw_if(q >= (uint64_t{1} << 31) || N < 2 || (N & (N - 1)) != 0,
             "GL NTT: a power-of-two length and a modulus below 2^31");
    const uint64_t twist_inv = powmod(twist, q - 2, q);
    const auto mul = [q](uint64_t a, uint64_t b) { return naive_mul_mod_u64(a, b, q); };
    MyVector<uint64_t> forward = bit_reversed_stage_powers(N, w, uint64_t{1}, mul);
    MyVector<uint64_t> inverse = bit_reversed_stage_powers(N, powmod(w, q - 2, q), uint64_t{1}, mul);
    for (uint64_t m = 1, k = N >> 1; m < N; m <<= 1, k >>= 1) {
        const uint64_t twist_k = powmod(twist, k, q);
        for (uint64_t i = 0; i < m; ++i) forward[m + i] = naive_mul_mod_u64(forward[m + i], twist_k, q);
    }
    for (uint64_t m = N >> 1, k = 1; m > 0; m >>= 1, k <<= 1) {
        const uint64_t twist_k = powmod(twist_inv, k, q);
        for (uint64_t i = 0; i < m; ++i) inverse[m + i] = naive_mul_mod_u64(inverse[m + i], twist_k, q);
    }
    GLCyclicNTT plan;
    plan.q = static_cast<uint32_t>(q);
    plan.n = N;
    for (const auto& [source, words, shoups] : {std::tuple{&forward, &plan.forward, &plan.forward_shoup},
                                                std::tuple{&inverse, &plan.inverse, &plan.inverse_shoup}}) {
        for (const uint64_t value : *source) {
            words->push_back(static_cast<uint32_t>(value));
            shoups->push_back(compute_shoup_u32(words->back(), plan.q));
        }
    }
    plan.n_inv = static_cast<uint32_t>(powmod(N, q - 2, q));
    plan.n_inv_shoup = compute_shoup_u32(plan.n_inv, plan.q);
    plan.last_inverse = static_cast<uint32_t>(uint64_t{plan.inverse[1]} * plan.n_inv % plan.q);
    plan.last_inverse_shoup = compute_shoup_u32(plan.last_inverse, plan.q);
    return plan;
}

struct Twiddle {
    uint32_t w = 0;
    uint32_t shoup = 0;
};

enum class Output { Lazy, Canonical, Scaled };

inline uint32_t reduce(uint32_t value, uint32_t q) {
    return value >= q ? value - q : value;
}

inline uint32_t mul_lazy(uint32_t value, Twiddle t, uint32_t q) {
    const uint32_t quotient = static_cast<uint32_t>((uint64_t{value} * t.shoup) >> 32);
    return value * t.w - quotient * q;
}

// x, y in [0, 2q) -> x + w y, x - w y in [0, 2q).
inline void ct(uint32_t& x, uint32_t& y, Twiddle w, uint32_t q) {
    const uint32_t z = reduce(mul_lazy(y, w, q), q);
    const uint32_t xc = reduce(x, q);
    x = xc + z;
    y = xc - z + q;
}

// x, y in [0, 2q) -> x + y, w (x - y) in [0, 2q).
inline void gs(uint32_t& x, uint32_t& y, Twiddle w, uint32_t q) {
    const uint32_t xc = reduce(x, q);
    const uint32_t yc = reduce(y, q);
    x = xc + yc;
    y = mul_lazy(xc - yc + q, w, q);
}

template <bool Forward, Output Out>
void row_pair(uint32_t* x0, uint32_t* x1, size_t lanes, Twiddle w, Twiddle top, uint32_t q) {
    for (size_t lane = 0; lane < lanes; ++lane) {
        uint32_t x = x0[lane];
        uint32_t y = x1[lane];
        if constexpr (Forward) {
            ct(x, y, w, q);
        } else {
            gs(x, y, w, q);
        }
        if constexpr (Out == Output::Scaled) x = mul_lazy(x, top, q);
        if constexpr (Out != Output::Lazy) {
            x = reduce(x, q);
            y = reduce(y, q);
        }
        x0[lane] = x;
        x1[lane] = y;
    }
}

template <bool Forward>
void transform_rows(uint32_t* const* rows, size_t lanes, const GLCyclicNTT& plan, bool normalize = true) {
    const size_t n = plan.n;
    const Twiddle top{plan.n_inv, plan.n_inv_shoup};
    for (size_t step = 1; step < n; step <<= 1) {
        const size_t m = Forward ? step : n / (2 * step);
        const size_t t = n / (2 * m);
        const bool last = 2 * step == n;
        const bool scaled = !Forward && last && normalize;
        for (size_t i = 0; i < m; ++i) {
            const Twiddle w = scaled ? Twiddle{plan.last_inverse, plan.last_inverse_shoup}
                              : Forward ? Twiddle{plan.forward[m + i], plan.forward_shoup[m + i]}
                                        : Twiddle{plan.inverse[m + i], plan.inverse_shoup[m + i]};
            for (size_t j = 2 * i * t; j < 2 * i * t + t; ++j) {
                if (scaled) {
                    row_pair<Forward, Output::Scaled>(rows[j], rows[j + t], lanes, w, top, plan.q);
                } else if (last) {
                    row_pair<Forward, Output::Canonical>(rows[j], rows[j + t], lanes, w, top, plan.q);
                } else {
                    row_pair<Forward, Output::Lazy>(rows[j], rows[j + t], lanes, w, top, plan.q);
                }
            }
        }
    }
}

template <bool Forward>
void transform_line(uint32_t* values, const GLCyclicNTT& plan) {
    throw_if(plan.n > kMaxRows, "cyclic NTT line: length above 1024");
    std::array<uint32_t*, kMaxRows> rows;
    for (size_t r = 0; r < plan.n; ++r) rows[r] = values + r;
    transform_rows<Forward>(rows.data(), 1, plan, false);
}

GLRaderNTT make_rader_ntt(size_t p, uint64_t q) {
    GLRaderNTT plan;
    plan.phi = p - 1;
    const size_t phi = plan.phi;
    for (uint64_t candidate = 2; candidate < q && plan.zeta == 0; ++candidate) {
        const uint64_t root = powmod(candidate, (q - 1) / p, q);
        if (root != 1) plan.zeta = root;
    }
    throw_if<std::runtime_error>(plan.zeta == 0, "Failed to find primitive p-th root modulo q");
    std::tie(plan.generator_powers, plan.inverse_generator_powers) = rader_generator_powers(p);
    const size_t length = rader_convolution_length(phi);
    throw_if((q - 1) % length != 0, "Requested Rader convolution length does not divide q - 1");
    plan.convolution = make_cyclic_ntt(length, q, powmod(primitive_root_mod_prime(q), (q - 1) / length, q));
    const uint32_t q32 = plan.convolution.q, n_inv = plan.convolution.n_inv, neg_n_inv = n_inv == 0 ? 0 : q32 - n_inv;
    plan.inv_p = static_cast<uint32_t>(mod_inverse(p % q, q));
    plan.inv_p_shoup = compute_shoup_u32(plan.inv_p, q32);
    const auto kernel = [&](uint64_t root, uint64_t scale, uint32_t dc, MyVector<uint32_t>& words,
                            MyVector<uint32_t>& shoups) {
        MyVector<uint32_t> powers(p);
        for (uint64_t t = 0, cur = 1; t < p; ++t, cur = naive_mul_mod_u64(cur, root, q))
            powers[t] = static_cast<uint32_t>(cur);
        words.assign(length, 0u);
        for (size_t i = 0; i < phi; ++i) words[i] = powers[plan.inverse_generator_powers[i]];
        transform_line<true>(words.data(), plan.convolution);
        for (uint32_t& word : words) word = static_cast<uint32_t>(naive_mul_mod_u64(word, scale, q));
        words[0] = dc;
        for (const uint32_t word : words) shoups.push_back(compute_shoup_u32(word, q32));
    };
    kernel(plan.zeta, n_inv, neg_n_inv, plan.forward_kernel, plan.forward_kernel_shoup);
    kernel(mod_inverse(plan.zeta, q), naive_mul_mod_u64(n_inv, plan.inv_p, q),
           static_cast<uint32_t>(uint64_t{plan.inv_p} * neg_n_inv % q32), plan.inverse_kernel,
           plan.inverse_kernel_shoup);
    return plan;
}

// The upper half of a longer convolution folds back; dc joins the zero frequency.
void rader_convolution_u32(uint32_t* spectrum, const GLRaderNTT& plan, const MyVector<uint32_t>& kernel,
                           const MyVector<uint32_t>& kernel_shoup, uint32_t dc) {
    const size_t phi = plan.phi, length = plan.convolution.n;
    const uint32_t q = plan.convolution.q;
    std::fill(spectrum + phi, spectrum + length, 0u);
    transform_line<true>(spectrum, plan.convolution);
    for (size_t i = 0; i < length; ++i) spectrum[i] = mul_mod_shoup_u32(spectrum[i], kernel[i], kernel_shoup[i], q);
    spectrum[0] = reduce(spectrum[0] + dc, q);
    transform_line<false>(spectrum, plan.convolution);
    for (size_t i = 0; i + phi < length; ++i) spectrum[i] = reduce(spectrum[i] + spectrum[i + phi], q);
}

void forward_rader_u32(uint32_t* coefficients, const GLRaderNTT& plan) {
    const size_t phi = plan.phi;
    const bool padded = plan.convolution.n != phi;
    const uint32_t q = plan.convolution.q, constant = coefficients[0];
    alignas(64) std::array<uint32_t, kMaxRows> spectrum;
    for (size_t index = 0; index < phi; ++index) {
        const size_t coefficient = plan.generator_powers[index];
        spectrum[index] = coefficient < phi ? coefficients[coefficient] : 0;
    }
    // Kernel entry 0 turns the zero-frequency term into -sum/N; the constant coefficient is then added back.
    rader_convolution_u32(spectrum.data(), plan, plan.forward_kernel, plan.forward_kernel_shoup, padded ? 0 : constant);
    for (size_t output = 0; output < phi; ++output) {
        const uint32_t value = spectrum[output == 0 ? 0 : phi - output];
        coefficients[output] = padded ? reduce(value + constant, q) : value;
    }
}

void inverse_rader_u32(uint32_t* evaluations, const GLRaderNTT& plan) {
    const size_t phi = plan.phi;
    const uint32_t q = plan.convolution.q;
    alignas(64) std::array<uint32_t, kMaxRows> spectrum;
    std::copy_n(evaluations, phi, spectrum.begin());
    uint32_t sum = 0;
    for (size_t index = 0; index < phi; ++index) sum = reduce(sum + evaluations[index], q);
    const uint32_t eval_sum_scaled = mul_mod_shoup_u32(sum, plan.inv_p, plan.inv_p_shoup, q);
    rader_convolution_u32(spectrum.data(), plan, plan.inverse_kernel, plan.inverse_kernel_shoup, 0);
    const uint32_t skipped = spectrum[phi >> 1];
    const uint32_t eval_at_one = skipped == 0 ? 0 : q - skipped;
    evaluations[0] = reduce(eval_at_one + eval_sum_scaled, q);
    for (size_t index = 0; index < phi; ++index) {
        const size_t coefficient = plan.inverse_generator_powers[index];
        if (coefficient < phi) evaluations[coefficient] = reduce(eval_at_one + spectrum[index], q);
    }
}

void x_slice_u32(GLPoly2D& poly, const GLCyclicNTT& plan, bool forward) {
    throw_if(plan.n > kMaxRows, "GL uint32 NTT supports at most 1024 rows");
    std::array<uint32_t*, kMaxRows> rows;
    for (size_t x = 0; x < plan.n; ++x) rows[x] = poly.data.data() + x * poly.phi_p;
    (forward ? transform_rows<true> : transform_rows<false>)(rows.data(), poly.phi_p, plan, true);
}

void w_slice_u32(GLPoly2D& poly, const GLRaderNTT& plan, bool forward) {
    throw_if(plan.convolution.n > kMaxRows, "GL uint32 W transform: convolution above 1024");
    for (size_t x = 0; x < poly.n; ++x) (forward ? forward_rader_u32 : inverse_rader_u32)(poly.data.data() + x * poly.phi_p, plan);
}

template <bool Forward>
void y_ntt_u32(const MyVector<GLPoly3D*>& polys, const MyVector<const GLNTTPlan*>& plans, size_t n) {
    throw_if(n > kMaxRows, "GL uint32 NTT supports at most 1024 rows");
    const size_t lanes = polys.front()->u_slices.front().data.size();
    const size_t chunks = (lanes + kYChunk - 1) / kYChunk;
    const size_t tasks = polys.size() * 2 * chunks;
    #pragma omp parallel for
    for (size_t task = 0; task < tasks; ++task) {
        const size_t slot = task / (2 * chunks);
        const bool is_u = (task / chunks) % 2 == 0;
        const size_t begin = (task % chunks) * kYChunk;
        auto& slices = is_u ? polys[slot]->u_slices : polys[slot]->v_slices;
        const GLCyclicNTT& plan = is_u ? plans[slot]->x_plus : plans[slot]->x_minus;
        std::array<uint32_t*, kMaxRows> rows;
        for (size_t y = 0; y < n; ++y) rows[y] = slices[y].data.data() + begin;
        transform_rows<Forward>(rows.data(), std::min(kYChunk, lanes - begin), plan);
    }
}

}  // namespace

GLSplitModulusInfo gl_make_split_modulus_info(uint64_t q) {
    const uint64_t i_root = find_sqrt_minus_one_mod_q(q);
    const uint64_t inv_two = mod_inverse(2 % q, q);
    const uint64_t inv_two_i = mod_inverse((2 * i_root) % q, q);
    return GLSplitModulusInfo{
        q,
        i_root,
        compute_shoup_u32(static_cast<uint32_t>(i_root), static_cast<uint32_t>(q)),
        inv_two,
        compute_shoup_u32(static_cast<uint32_t>(inv_two), static_cast<uint32_t>(q)),
        inv_two_i,
        compute_shoup_u32(static_cast<uint32_t>(inv_two_i), static_cast<uint32_t>(q)),
        ~uint64_t{0} / q,
    };
}

GLNTTPlan gl_make_ntt_plan(size_t n, size_t p, const GLSplitModulusInfo& split) {
    const uint64_t q = split.modulus;
    const uint64_t zeta = find_primitive_4n_root_mod_q(q, n, split.i_root);
    const bool plus_first = powmod(zeta, static_cast<uint64_t>(n), q) == split.i_root;
    const uint64_t alpha_plus = plus_first ? zeta : powmod(zeta, 3, q);
    const uint64_t alpha_minus = plus_first ? powmod(zeta, 3, q) : zeta;
    const uint64_t omega_x = powmod(zeta, 4, q);
    return GLNTTPlan{
        q,
        n,
        omega_x,
        alpha_plus,
        alpha_minus,
        make_cyclic_ntt(n, q, omega_x, alpha_plus),
        make_cyclic_ntt(n, q, omega_x, alpha_minus),
        make_rader_ntt(p, q),
    };
}

MyVector<size_t> gl_x_eval_dst_to_src_map(const GLNTTPlan& plan, uint64_t index, uint64_t dst_twist,
                                          uint64_t src_twist, const MyVector<size_t>& bit_reverse) {
    throw_if(bit_reverse.size() != plan.n, "gl_x_eval_dst_to_src_map: invalid bit-reversal table");
    const uint64_t q = plan.q;
    const uint64_t ratio = naive_mul_mod_u64(powmod(dst_twist, index, q), mod_inverse(src_twist, q), q);
    size_t offset = 0;
    for (uint64_t power = 1; power != ratio; power = naive_mul_mod_u64(power, plan.x_omega, q)) {
        throw_if<std::runtime_error>(++offset == plan.n, "gl_x_eval_dst_to_src_map: no X eval twist offset");
    }
    const size_t index_mod_n = static_cast<size_t>(index % plan.n);
    MyVector<size_t> dst_to_src(plan.n);
    for (size_t e = 0; e < plan.n; ++e) {
        dst_to_src[bit_reverse[e]] = bit_reverse[(index_mod_n * e + offset) % plan.n];
    }
    return dst_to_src;
}

void gl_transform_slice_domain_inplace(const GLNTTPlan& plan, GLPoly2D& u, GLPoly2D& v, GLDomain source_domain,
                                       GLDomain target_domain) {
    if (source_domain == target_domain) return;
    throw_if(u.n != v.n || u.phi_p != v.phi_p || u.n != plan.n || u.phi_p != plan.w_rader.phi,
             "GL uint32 slice transform dimensions do not match its plan");
    const bool source_x = gl_domain_has_x_eval(source_domain), target_x = gl_domain_has_x_eval(target_domain);
    const bool target_w = gl_domain_has_w_eval(target_domain);
    if (source_x && !target_x) gl_eval_x_pair_inplace(plan, u, v, false);
    if (gl_domain_has_w_eval(source_domain) != target_w) {
        w_slice_u32(u, plan.w_rader, target_w);
        w_slice_u32(v, plan.w_rader, target_w);
    }
    if (!source_x && target_x) gl_eval_x_pair_inplace(plan, u, v, true);
}

void gl_eval_x_pair_inplace(const GLNTTPlan& plan, GLPoly2D& u, GLPoly2D& v, bool forward) {
    x_slice_u32(u, plan.x_plus, forward);
    x_slice_u32(v, plan.x_minus, forward);
}

// The X and W transforms commute exactly, so each slice moves through the 2D transform.
void gl_transform_poly3d_batch_domain_inplace(const MyVector<const GLNTTPlan*>& plans, const MyVector<GLPoly3D*>& polys,
                                              GLDomain source_domain, GLDomain target_domain) {
    throw_if(plans.size() != polys.size(), "GL uint32 batch transform plan/polynomial count mismatch");
    if (source_domain == target_domain || polys.empty()) return;
    const size_t n = polys.front()->n;
    for (size_t slot = 0; slot < polys.size(); ++slot)
        throw_if(plans[slot]->n != n || polys[slot]->n != n || polys[slot]->phi_p != polys.front()->phi_p,
                 "GL uint32 batch transform shape mismatch");
    const bool source_y = gl_domain_has_y_eval(source_domain), target_y = gl_domain_has_y_eval(target_domain);
    const auto xw = [](GLDomain d) { return static_cast<GLDomain>(static_cast<uint8_t>(d) & 3); };
    if (source_y && !target_y) y_ntt_u32<false>(polys, plans, n);
    if (xw(source_domain) != xw(target_domain)) {
        #pragma omp parallel for
        for (size_t task = 0; task < polys.size() * n; ++task)
            gl_transform_slice_domain_inplace(*plans[task / n], polys[task / n]->u_slices[task % n],
                                              polys[task / n]->v_slices[task % n], xw(source_domain),
                                              xw(target_domain));
    }
    if (!source_y && target_y) y_ntt_u32<true>(polys, plans, n);
}
