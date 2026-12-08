#include "gl_context.hpp"
#include "gl/encoding/gl_encoding.hpp"
#include "util/throw_if.hpp"

#include "math/fft.hpp"
#include "math/ntt.hpp"
#include "math/modarith.hpp"

#include <algorithm>
#include <functional>
#include <cmath>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <omp.h>

GLKeySeed gl_draw_key_seed() {
    GLKeySeed s;
    std::random_device rd;
    for (uint32_t& w : s.w) w = static_cast<uint32_t>(rd());
    s.active = true;
    return s;
}

namespace {

// Uniform ternary secret from 2-bit OS random samples (3 is rejected).
inline MyVector<int8_t> generate_uniform_ternary_secret(size_t N) {
    MyVector<int8_t> sk(N);
    MyVector<uint8_t> buf(4096);
    for (size_t i = 0; i < N;) {
        os_random_fill(buf.data(), buf.size());
        for (size_t b = 0; b < buf.size() && i < N; ++b) {
            for (int k = 0; k < 4 && i < N; ++k) {
                const uint8_t r = (buf[b] >> (2 * k)) & 0x03u;
                if (r != 3u) sk[i++] = static_cast<int8_t>(static_cast<int>(r) - 1);
            }
        }
    }
    return sk;
}

inline MyVector<int8_t> generate_hamming_weight_ternary_secret(size_t N, size_t hamming_weight,
                                                              std::mt19937_64 rng) {
    if (hamming_weight > N) throw std::invalid_argument("secret Hamming weight exceeds the secret dimension");
    MyVector<size_t> indices(N);
    std::iota(indices.begin(), indices.end(), size_t{0});
    std::shuffle(indices.begin(), indices.end(), rng);
    MyVector<int8_t> sk(N, int8_t{0});
    for (size_t i = 0; i < hamming_weight; ++i) {
        sk[indices[i]] = (rng() & 1ULL) == 0ULL ? int8_t{-1} : int8_t{1};
    }
    return sk;
}

// Unbiased uniform draw in [0, modulus) by multiply-high with rejection.
inline uint64_t sample_uniform_mod_u64(std::mt19937_64& gen, uint64_t modulus) {
    unsigned __int128 m = static_cast<unsigned __int128>(gen()) * modulus;
    uint64_t lo = static_cast<uint64_t>(m);
    if (lo < modulus) {
        const uint64_t threshold = (uint64_t{0} - modulus) % modulus;
        while (lo < threshold) {
            m = static_cast<unsigned __int128>(gen()) * modulus;
            lo = static_cast<uint64_t>(m);
        }
    }
    return static_cast<uint64_t>(m >> 64);
}

inline uint64_t x_automorphism_index(size_t n, int64_t step) {
    return powmod(
        uint64_t{5},
        static_cast<uint64_t>(gl_positive_mod(step, n)),
        4ULL * static_cast<uint64_t>(n));
}

inline GLSplitPoly2D secret_key_split_coeff(const MyVector<int8_t>& secret_key,
                                            size_t n,
                                            size_t phi_p,
                                            const GLSplitModulusInfo& split) {
    GLSplitPoly2D poly(n, phi_p);
    for (size_t x = 0; x < n; ++x) {
        for (size_t w = 0; w < phi_p; ++w) {
            const size_t base = w * (2 * n) + 2 * x;
            const auto [u, v] = signed_to_split({secret_key[base], secret_key[base + 1]}, split);
            poly.u(x, w) = static_cast<uint32_t>(u);
            poly.v(x, w) = static_cast<uint32_t>(v);
        }
    }
    return poly;
}

inline MyVector<GLSplitSecretKeyEval> build_secret_key_eval_cache(const MyVector<int8_t>& secret_key,
                                                                  size_t n,
                                                                  size_t phi_p,
                                                                  const GLBasis& basis) {
    MyVector<GLSplitSecretKeyEval> out;
    out.reserve(basis.splits.size());
    for (std::size_t limb = 0; limb < basis.splits.size(); ++limb) {
        GLSplitPoly2D poly = secret_key_split_coeff(secret_key, n, phi_p, basis.splits[limb]);
        gl_transform_slice_domain_inplace(basis.plans[limb], poly.u, poly.v, GLDomain::Coeff, GLDomain::EvalXW);
        out.emplace_back(
            GLSplitSecretKeyEval{std::move(poly.u.data), std::move(poly.v.data)});
    }
    return out;
}

// sigma(s) on each limb: slot (h, x, w) reads (h ^ swap, x[h][x], w[w]).
MyVector<GLSplitSecretKeyEval> permute(std::span<const GLSplitSecretKeyEval> evals, const GLSlotMap& m) {
    const size_t n = m.x[0].size(), phi = m.w.size();
    MyVector<GLSplitSecretKeyEval> out(evals.size());
    for (size_t l = 0; l < evals.size(); ++l)
        for (size_t h = 0; h < 2; ++h) {
            const uint32_t* src = ((h ^ m.swap) ? evals[l].v : evals[l].u).data();
            auto& dst = h ? out[l].v : out[l].u;
            dst.resize(n * phi);
            for (size_t x = 0; x < n; ++x)
                for (size_t w = 0; w < phi; ++w) dst[x * phi + w] = src[m.x[h][x] * phi + m.w[w]];
        }
    return out;
}

MyVector<GLSplitSecretKeyEval> square(std::span<const GLSplitSecretKeyEval> evals, const GLBasis& basis) {
    MyVector<GLSplitSecretKeyEval> out;
    for (size_t l = 0; l < evals.size(); ++l) {
        auto& e = out.emplace_back(GLSplitSecretKeyEval{evals[l].u, evals[l].v});
        for (auto* half : {&e.u, &e.v})
            for (uint32_t& x : *half) x = static_cast<uint32_t>(uint64_t{x} * x % basis.splits[l].modulus);
    }
    return out;
}


// -(5^j - 1) / 4 makes X -> X^(5^nu) an additive row rotation of the twisted FFT.
MyVector<size_t> build_perm_5powers_to_linear(size_t n) {
    MyVector<size_t> perm(n);
    for (uint64_t j = 0, cur = 1; j < n; ++j, cur = cur * 5 % (4 * n)) perm[j] = (n - ((cur - 1) >> 2) % n) % n;
    return perm;
}

GLFFTPlan make_gl_fft_plan(size_t n) {
    const Complex zeta0 = std::exp(Complex(0.0, M_PI / (2.0 * double(n))));
    return GLFFTPlan{
        n,
        build_bit_reverse_permutation(n),
        fft_twiddles(n, false, zeta0),
        fft_twiddles(n, true, zeta0),
    };
}

MyVector<int64_t> unique_rotations(const MyVector<int64_t>& rotations, size_t m) {
    MyVector<int64_t> out;
    for (int64_t r : rotations)
        if (const int64_t k = gl_positive_mod(r, m); k && std::find(out.begin(), out.end(), k) == out.end())
            out.push_back(k);
    return out;
}

// out[dst] = in[src] with unit(src) = unit(dst) g^step mod p.
MyVector<uint32_t> w_src_by_dst(const GLRaderFFTPlan& plan, size_t step) {
    const size_t phi = plan.p - 1;
    MyVector<uint32_t> unit_to_index(plan.p, 0), src_by_dst(phi);
    for (size_t index = 0; index < phi; ++index) unit_to_index[plan.generator_powers[index]] = uint32_t(index);
    const uint64_t factor = plan.generator_powers[step % phi];
    for (size_t dst = 0; dst < phi; ++dst)
        src_by_dst[dst] = unit_to_index[static_cast<size_t>(
            (static_cast<unsigned __int128>(plan.generator_powers[dst]) * factor) % plan.p)];
    return src_by_dst;
}

// ChaCha tiles from first_tile on, converted out of Montgomery form by (2^32)^-1 mod q.
void expand_seeded_a(const GLKeySeed& seed, size_t part, size_t limb, uint64_t q, GLSplitPoly2D& a,
                     size_t first_tile) {
    const size_t n = a.n(), phi_p = a.phi_p();
    const uint32_t r_inv = static_cast<uint32_t>(mod_inverse((uint64_t{1} << 32) % q, q));
    const uint32_t r_inv_shoup = compute_shoup_u32(r_inv, static_cast<uint32_t>(q));
    const uint32_t mu = static_cast<uint32_t>((uint64_t{1} << 32) / q);
    for (uint32_t uv = 0; uv < 2; ++uv) {
        auto& dst = uv == 0 ? a.u.data : a.v.data;
        const uint32_t elem = gl_key_seed_elem(static_cast<uint32_t>(part), static_cast<uint32_t>(limb), 1u, uv);
        for (size_t tile = 0; tile < n * phi_p / 16; ++tile) {
            uint32_t words[16];
            gl_key_seed_expand_tile(seed.w, kGlKeySeedFamilyGaloisDiagonal, elem,
                                    static_cast<uint32_t>(first_tile + tile), static_cast<uint32_t>(q), words, mu);
            for (size_t slot = 0; slot < 16; ++slot) {
                const size_t index = tile * 16 + slot;
                dst[(index % n) * phi_p + index / n] =
                    mul_mod_shoup_u32(words[slot], r_inv, r_inv_shoup, static_cast<uint32_t>(q));
            }
        }
    }
}


// Published Q and P limbs, gadget digits, message factor P_m / divisor and a big key's a-half seed.
struct KeyShape {
    size_t q = 0, p = 0, message_p = 0, divisor = 1;
    std::vector<std::vector<uint32_t>> digits;
    GLKeySeed seed{};
    size_t seed_tile = 0;
};

std::vector<std::vector<uint32_t>> limb_digits(size_t q, size_t width) {
    std::vector<std::vector<uint32_t>> digits((q + width - 1) / width);
    for (uint32_t l = 0; l < q; ++l) digits[l / width].push_back(l);
    return digits;
}

using GLNoise = std::pair<MyVector<int64_t>, MyVector<int64_t>>;

std::mt19937_64& key_rng() {
    static thread_local std::mt19937_64 gen = gl_seeded_mt19937_64();
    return gen;
}

// One limb of the key equation, b = e + c m - a s; a is drawn from gen unless gen is null.
void encrypt_limb(GLSplitPoly2D& b, GLSplitPoly2D& a, const GLSplitSecretKeyEval& s, const GLNoise& e,
                  const GLSplitSecretKeyEval* m, uint64_t c, const GLSplitModulusInfo& split, const GLNTTPlan& plan,
                  std::mt19937_64* gen) {
    const auto q = static_cast<uint32_t>(split.modulus), c32 = static_cast<uint32_t>(c);
    const uint32_t c_shoup = compute_shoup_u32(c32, q);
    signed_to_split_n(e.first.data(), e.second.data(), b.u.data.data(), b.v.data.data(), b.size(), split);
    gl_transform_slice_domain_inplace(plan, b.u, b.v, GLDomain::Coeff, GLDomain::EvalXW);
    for (size_t i = 0; m && i < b.size(); ++i) {
        b.u.data[i] = uint32_t(add_mod_q(b.u.data[i], mul_mod_shoup_u32(m->u[i], c32, c_shoup, q), q));
        b.v.data[i] = uint32_t(add_mod_q(b.v.data[i], mul_mod_shoup_u32(m->v[i], c32, c_shoup, q), q));
    }
    for (size_t i = 0; gen && i < b.size(); ++i) {
        a.u.data[i] = static_cast<uint32_t>(sample_uniform_mod_u64(*gen, q));
        a.v.data[i] = static_cast<uint32_t>(sample_uniform_mod_u64(*gen, q));
    }
    gl_add_secret_product(b.u, b.v, a.u, a.v, s, split, /*subtract=*/true);
}

// P_m times the source mod 2^r as packed planes; |source| sits far inside the shadow range, so the fold is exact.
std::array<MyVector<int32_t>, 2> sprout_message(const GLHostContext& ctx, std::span<const GLSplitSecretKeyEval> source,
                                                size_t message_p) {
    const GLBasis& shadows = ctx.bases.sprout;
    const size_t n = ctx.params.getN(), phi = ctx.params.getPhi(), r = ctx.params.getSproutConfig().top_sprout_bits;
    MyVector<GLSplitPoly2D> coeff(source.size(), GLSplitPoly2D(n, phi));
    #pragma omp parallel for
    for (size_t j = 0; j < coeff.size(); ++j) {
        coeff[j].u.data = source[j].u, coeff[j].v.data = source[j].v;
        gl_transform_slice_domain_inplace(shadows.plans[j], coeff[j].u, coeff[j].v, GLDomain::EvalXW, GLDomain::Coeff);
    }
    std::array<MyVector<int32_t>, 2> out{MyVector<int32_t>(n * phi), MyVector<int32_t>(n * phi)};
    gl_fold_shadows(shadows.splits, r, n * phi, [&](size_t j, size_t i) {
        return split_to_real_imag(coeff[j].u.data[i], coeff[j].v.data[i], shadows.splits[j]);
    }, out[0].data(), out[1].data());
    const uint64_t pm = product_mod_pow2(message_p, [&](size_t i) { return ctx.params.getKSAuxModuli()[i]; }, r);
    for (auto& plane : out)
        for (int32_t& x : plane) x = static_cast<int32_t>(gl_sprout_center(int64_t(uint64_t(int64_t(x)) * pm), r));
    return out;
}

// One digit's sprout part: per shadow b = e - a s, folded mod 2^r, plus the packed message.
GLSproutKeyPart sprout_part(const GLHostContext& ctx, const GLNoise& e, std::span<const GLSplitSecretKeyEval> target,
                            const std::array<MyVector<int32_t>, 2>* message) {
    const GLBasis& shadows = ctx.bases.sprout;
    const size_t n = ctx.params.getN(), phi = ctx.params.getPhi(), r = ctx.params.getSproutConfig().top_sprout_bits;
    GLSproutKeyPart part{MyVector<int32_t>(n * phi), MyVector<int32_t>(n * phi), MyVector<int32_t>(n * phi),
                         MyVector<int32_t>(n * phi)};
    gl_sample_packed_uniform(gl_sprout_seed(), r, part.a_re.data(), part.a_im.data(), n * phi);
    MyVector<GLSplitPoly2D> b(shadows.splits.size(), GLSplitPoly2D(n, phi));
    #pragma omp parallel for
    for (size_t j = 0; j < b.size(); ++j) {
        GLSplitPoly2D a(n, phi);
        signed_to_split_n(part.a_re.data(), part.a_im.data(), a.u.data.data(), a.v.data.data(), n * phi, shadows.splits[j]);
        gl_transform_slice_domain_inplace(shadows.plans[j], a.u, a.v, GLDomain::Coeff, GLDomain::EvalXW);
        encrypt_limb(b[j], a, target[j], e, nullptr, 0, shadows.splits[j], shadows.plans[j], nullptr);
        gl_transform_slice_domain_inplace(shadows.plans[j], b[j].u, b[j].v, GLDomain::EvalXW, GLDomain::Coeff);
    }
    gl_fold_shadows(shadows.splits, r, n * phi, [&](size_t j, size_t i) {
        return split_to_real_imag(b[j].u.data[i], b[j].v.data[i], shadows.splits[j]);
    }, part.b_re.data(), part.b_im.data());
    for (size_t i = 0; message && i < n * phi; ++i) {
        part.b_re[i] = static_cast<int32_t>(gl_sprout_center(int64_t(part.b_re[i]) + (*message)[0][i], r));
        part.b_im[i] = static_cast<int32_t>(gl_sprout_center(int64_t(part.b_im[i]) + (*message)[1][i], r));
    }
    return part;
}

// Per digit b = e + c m - a s on every limb, one noise draw per digit; P limbs carry m only if message_p < p.
MyVector<GLHybridSwitchKeyPart> small_key(const GLHostContext& ctx, const GLSecretEvals& source,
                                          const GLSecretEvals& target, const KeyShape& shape,
                                          MyVector<GLSproutKeyPart>* sprout = nullptr) {
    const GLParams& params = ctx.params;
    const size_t n = params.getN(), phi = params.getPhi(), Q = params.getModuli().size(), P = params.getKSAuxModuli().size();
    const auto message = sprout ? sprout_message(ctx, source.sprout, shape.p) : std::array<MyVector<int32_t>, 2>{};
    std::mt19937_64& gen = key_rng();
    MyVector<GLHybridSwitchKeyPart> out(shape.digits.size());
    if (sprout) sprout->clear();
    for (size_t d = 0; d < shape.digits.size(); ++d) {
        // Not a structured binding: the OpenMP region below captures it.
        const GLNoise noise = gl_sample_split_noise(n * phi, params.getNoiseStddev());
        auto& part = out[d];
        part.a_qp.assign(Q + P, GLSplitPoly2D(0, 0));
        part.b_qp.assign(Q + P, GLSplitPoly2D(0, 0));
        MyVector<uint64_t> seeds(Q + P);
        for (uint64_t& seed : seeds) seed = gen();
        #pragma omp parallel for schedule(dynamic)
        for (size_t limb = 0; limb < Q + P; ++limb) {
            const bool is_q = limb < Q;
            const size_t j = is_q ? limb : limb - Q;
            if (j >= (is_q ? shape.q : shape.p)) continue;
            const GLBasis& basis = is_q ? ctx.bases.q : ctx.bases.p;
            const uint64_t q = basis.splits[j].modulus;
            const auto& digit = shape.digits[d];
            const bool carries = is_q ? std::find(digit.begin(), digit.end(), limb) != digit.end() : shape.message_p < shape.p;
            uint64_t c = mod_inverse(shape.divisor % q, q);
            for (size_t i = 0; i < shape.message_p; ++i) c = naive_mul_mod_u64(c, params.getKSAuxModuli()[i] % q, q);
            GLSplitPoly2D a(n, phi), b(n, phi);
            std::mt19937_64 limb_gen(seeds[limb]);
            if (shape.seed.active) expand_seeded_a(shape.seed, d, limb, q, a, shape.seed_tile);
            encrypt_limb(b, a, (is_q ? target.q : target.p)[j], noise, carries ? &(is_q ? source.q : source.p)[j] : nullptr,
                         c, basis.splits[j], basis.plans[j], shape.seed.active ? nullptr : &limb_gen);
            if (!shape.seed.active) part.a_qp[limb] = std::move(a);
            part.b_qp[limb] = std::move(b);
        }
        if (sprout) sprout->push_back(sprout_part(ctx, noise, target.sprout, d ? nullptr : &message));
    }
    return out;
}

// Built in a fixed order: secrets, tables, secret caches, then the keys in sampler order (reordering changes every
// later key).

// The dense and (with bootstrap keys) the sparse ternary secret.
std::pair<MyVector<int8_t>, MyVector<int8_t>> sample_secrets(const GLParams& params) {
    const size_t size = params.getN() * 2 * params.getPhi(), h = params.getDenseSecretKeyHammingWeight();
    auto dense = h ? generate_hamming_weight_ternary_secret(size, h, gl_seeded_mt19937_64())
                   : generate_uniform_ternary_secret(size);
    if (!params.bts_keys) return {std::move(dense), {}};
    return {std::move(dense), generate_hamming_weight_ternary_secret(size, params.getSparseSecretKeyHammingWeight(),
                                                                     gl_seeded_mt19937_64())};
}

GLBases build_bases(const GLParams& params) {
    const auto basis = [&](std::span<const uint64_t> moduli) {
        GLBasis out;
        for (const uint64_t q : moduli) {
            out.splits.push_back(gl_make_split_modulus_info(q));
            out.plans.emplace_back(gl_make_ntt_plan(params.getN(), params.getP(), out.splits.back()));
        }
        return out;
    };
    return {basis(params.getModuli()), basis(params.getKSAuxModuli()),
            basis(params.sproutEnabled() ? params.getShadowModuli() : std::vector<uint64_t>{})};
}

GLRotationTables build_rotation_tables(const GLParams& params, const GLBases& bases, const GLRaderFFTPlan& w_plan) {
    const size_t n = params.getN(), phi = params.getPhi();
    GLRotationTables t;
    const auto bit_reverse = build_bit_reverse_permutation(n);
    MyVector<uint32_t> identity_x(n), identity_w(phi);
    std::iota(identity_x.begin(), identity_x.end(), 0u), std::iota(identity_w.begin(), identity_w.end(), 0u);
    // X -> X^index on the X slots; one map serves every limb, so the given plans must agree.
    const auto x_map = [&](uint64_t index, std::initializer_list<const GLBasis*> checked) {
        GLSlotMap m{.w = identity_w};
        for (const GLBasis* basis : checked)
            for (const GLNTTPlan& plan : basis->plans)
                for (size_t h = 0; h < 2; ++h) {
                    const uint64_t twist = h ? plan.x_minus_twist_root : plan.x_plus_twist_root;
                    const auto map = gl_x_eval_dst_to_src_map(plan, index, twist, twist, bit_reverse);
                    const MyVector<uint32_t> map32(map.begin(), map.end());
                    if (m.x[h].empty()) m.x[h] = map32;
                    throw_if(map32 != m.x[h], "gl_context: an X slot map depends on the modulus");
                }
        return m;
    };
    // Conjugation: X -> X^-1 reverses the X slots, W -> W^-1 = W^(g^(phi / 2)), and the halves swap.
    const MyVector<uint32_t> reversed(identity_x.rbegin(), identity_x.rend());
    t.sigma[-1] = {.x = {reversed, reversed}, .w = w_src_by_dst(w_plan, phi / 2), .swap = true};
    for (const int64_t step : unique_rotations(params.getXRotations(), n))
        t.sigma[step] = x_map(x_automorphism_index(n, step), {&bases.q, &bases.p, &bases.sprout});
    for (const int64_t step : unique_rotations(params.getWRotations(), phi))
        t.sigma[int64_t(n) * step] = {.x = {identity_x, identity_x}, .w = w_src_by_dst(w_plan, size_t(step))};
    // Y -> X^t evaluates Y at the t-th power of each X root.
    t.diagonal_y_slots.resize(2 * n * n);
    for (size_t k = 0; k < n; ++k) {
        const GLSlotMap m = x_map(1 + 4 * k, {&bases.q, &bases.p});
        for (size_t h = 0; h < 2; ++h) std::copy(m.x[h].begin(), m.x[h].end(), t.diagonal_y_slots.begin() + (h * n + k) * n);
    }
    return t;
}

// The secret on the Q and P limbs; on the sprout shadows only for the dense secret (nothing reads the sparse ones).
GLSecretEvals build_secret_evals(const GLParams& params, const GLBases& bases, const MyVector<int8_t>& secret,
                                 bool sprout) {
    if (secret.empty()) return {};
    const auto evals = [&](const GLBasis& basis) {
        MyVector<GLSplitSecretKeyEval> out = build_secret_key_eval_cache(secret, params.getN(), params.getPhi(), basis);
        #pragma omp parallel for
        for (size_t limb = 0; limb < out.size(); ++limb) {
            auto& e = out[limb];
            const uint64_t q = basis.splits[limb].modulus;
            for (const auto& [w, shoup] : {std::pair{&e.u, &e.u_shoup}, std::pair{&e.v, &e.v_shoup}}) {
                shoup->resize(w->size());
                for (size_t i = 0; i < w->size(); ++i)
                    (*shoup)[i] = static_cast<uint32_t>((static_cast<uint64_t>((*w)[i]) << 32) / q);
            }
        }
        return out;
    };
    return {evals(bases.q), evals(bases.p), sprout ? evals(bases.sprout) : MyVector<GLSplitSecretKeyEval>{}};
}

// One small key over q Q and p P limbs: code -2 encrypts s^2, any other code sigma(s) through its slot map.
void generate_small_key(const GLHostContext& ctx, int64_t code, size_t q, size_t p, bool graft,
                        GLSmallKeyFamily& family) {
    const auto& dense = ctx.secrets.dense;
    const auto source = [&](std::span<const GLSplitSecretKeyEval> evals, const GLBasis& b) {
        return code == -2 ? square(evals, b) : permute(evals, ctx.rotations.sigma.at(code));
    };
    const GLSecretEvals evals{source(std::span(dense.q).first(q), ctx.bases.q), {},
                              graft ? source(dense.sprout, ctx.bases.sprout) : MyVector<GLSplitSecretKeyEval>{}};
    family.w32 = small_key(ctx, evals, dense, {.q = q, .p = p, .message_p = p, .digits = gl_hybrid_gadget_digits(ctx.params, q)},
                           graft ? &family.sprout : nullptr);
}

struct KeyJob {
    size_t cost;
    std::function<void()> run;
};

// K1 = SYinv and K2 = SX SYinv: one job per Galois diagonal k, source SYinv(Y -> X^(1 + 4k)) (times s for K2).
void generate_big_key(const GLHostContext& ctx, std::vector<KeyJob>& jobs, std::span<const GLSplitSecretKeyEval> conj,
                      size_t supported_q, bool k2, MyVector<GLHybridSwitchKeyPart3D>& family, size_t single_p = 0,
                      bool normalized = false, std::span<const GLSplitSecretKeyEval> conj_p = {}) {
    const GLParams& params = ctx.params;
    const size_t n = params.getN(), phi = params.getPhi(), q_count = params.getModuli().size();
    const size_t qp_count = q_count + params.getKSAuxModuli().size();
    const size_t key_p = conj_p.empty() ? (single_p ? single_p : qp_count - q_count) : conj_p.size();
    const KeyShape shape{.q = supported_q, .p = key_p, .message_p = single_p ? single_p : key_p,
                         .divisor = normalized ? n : 1,
                         .digits = single_p ? limb_digits(supported_q, supported_q) : gl_hybrid_gadget_digits(params, supported_q),
                         .seed = gl_draw_key_seed()};
    for (size_t d = 0; d < shape.digits.size(); ++d) {
        auto& part = family.emplace_back(GLHybridSwitchKeyPart3D{.a_seed = shape.seed});
        for (size_t limb = 0; limb < qp_count; ++limb) {
            part.a_qp.emplace_back(0, 0);
            auto& b = part.b_qp.emplace_back(0, 0);
            if ((limb >= supported_q && limb < q_count) || limb >= q_count + key_p) continue;
            b.n = n;
            b.phi_p = phi;
            b.u_slices.resize(n, GLPoly2D(0, 0));
            b.v_slices.resize(n, GLPoly2D(0, 0));
        }
    }
    for (size_t k = 0; k < n; ++k)
        jobs.push_back({(supported_q + key_p) * shape.digits.size(), [&ctx, conj, conj_p, k2, &family, shape, k] {
            const size_t n = ctx.params.getN(), phi = ctx.params.getPhi(), q = shape.q;
            const auto& slots = ctx.rotations.diagonal_y_slots;
            GLSlotMap diagonal{.w = MyVector<uint32_t>(phi)};
            std::iota(diagonal.w.begin(), diagonal.w.end(), 0u);
            for (size_t h = 0; h < 2; ++h)
                diagonal.x[h].assign(slots.begin() + (h * n + k) * n, slots.begin() + (h * n + k + 1) * n);
            GLSecretEvals source{permute(conj.first(q), diagonal), permute(conj_p, diagonal), {}};
            for (size_t limb = 0; k2 && limb < q; ++limb)
                for (size_t h = 0; h < 2; ++h) {
                    const uint64_t m = ctx.bases.q.splits[limb].modulus;
                    const auto& s = h ? ctx.secrets.dense.q[limb].v : ctx.secrets.dense.q[limb].u;
                    auto& dst = h ? source.q[limb].v : source.q[limb].u;
                    for (size_t i = 0; i < n * phi; ++i) dst[i] = static_cast<uint32_t>(uint64_t{dst[i]} * s[i] % m);
                }
            KeyShape at = shape;
            at.seed_tile = k * n * phi / 16;
            auto parts = small_key(ctx, source, ctx.secrets.dense, at);
            for (size_t d = 0; d < parts.size(); ++d)
                for (size_t limb = 0; limb < parts[d].b_qp.size(); ++limb) {
                    auto& b = family[d].b_qp[limb];
                    if (b.u_slices.empty()) continue;
                    b.u_slices[k] = std::move(parts[d].b_qp[limb].u);
                    b.v_slices[k] = std::move(parts[d].b_qp[limb].v);
                }
        }});
}

GLEvalKeys generate_eval_keys(const GLHostContext& context) {
    const GLParams& params = context.params;
    const GLSecrets& secrets = context.secrets;
    GLEvalKeys keys;
    std::vector<KeyJob> jobs;
    const GLRotationTables& rotations = context.rotations;
    const bool needs_k1 = params.conjugate_transpose_key_level.has_value();
    const bool needs_k2 = params.matmul_relin_key_level.has_value();
    const std::optional<size_t> k1_level = params.conjugate_transpose_key_level;
    const size_t big_q_limb_count = k1_level.has_value() ? *k1_level + 1 : params.getModuli().size();
    const size_t k2_q = params.matmul_relin_key_level.value_or(big_q_limb_count - 1) + 1;

    // Small keys: per code, one per P count at the highest level at most the code's cap with that count.
    std::vector<int64_t> codes;
    if (params.small_relinearization_key) codes.push_back(-2);
    for (const auto& entry : rotations.sigma)
        if (entry.first > 0 || params.small_conjugation_key) codes.push_back(entry.first);
    const auto& app = params.application_rotation_levels;
    for (const int64_t code : codes) {
        const size_t cap = params.smallKeyLevel(code);
        // A W BSGS bank step no application rotation uses is read only at its cap, ungrafted.
        const bool bank = code > 0 && app && !app->contains(code), graft = params.sproutEnabled() && !bank;
        for (size_t level = cap + 1; level-- > 0;) {
            const size_t p = params.getKeyswitchPCount(level);
            if (keys.small.contains({code, p}) || (bank && level != cap)) continue;
            jobs.push_back({(level + 1 + p) * gl_hybrid_gadget_digits(params, level + 1).size(),
                            [&context, code, q = level + 1, p, graft, f = &keys.small[{code, p}]] {
                                generate_small_key(context, code, q, p, graft, *f);
                            }});
        }
    }
    if (params.bts_keys)  // Q over the d2s units in one-limb digits and two P units
        jobs.push_back({2 * params.getDenseToSparseQUnits(), [&] {
            const size_t q = params.getDenseToSparseQUnits();
            keys.dense_to_sparse = small_key(context, secrets.dense, secrets.sparse,
                                             {.q = q, .p = 2, .message_p = 2, .digits = limb_digits(q, 1)});
        }});
    const GLSlotMap& conj = rotations.sigma.at(-1);
    const auto yinv = permute(std::span(secrets.dense.q).first(
        std::max(needs_k1 || needs_k2 ? big_q_limb_count : 0, params.stc_transpose_q_count)), conj);
    const auto sparse_q = params.cts_aks_p_count ? permute(secrets.sparse.q, conj) : MyVector<GLSplitSecretKeyEval>{};
    const auto sparse_p = permute(std::span(secrets.sparse.p).first(
        params.slice_x_p_count ? params.cts_aks_p_count + params.slice_x_p_count : 0), conj);
    if (needs_k1) generate_big_key(context, jobs, yinv, big_q_limb_count, false, keys.syinv);
    if (params.stc_transpose_p_count)
        generate_big_key(context, jobs, yinv, params.stc_transpose_q_count, false, keys.stc_transpose,
                         params.stc_transpose_p_count);
    if (params.cts_aks_p_count)
        generate_big_key(context, jobs, sparse_q, params.getModuli().size(), false, keys.cts_aks, params.cts_aks_p_count,
                         true, sparse_p);
    if (needs_k2) generate_big_key(context, jobs, yinv, k2_q, true, keys.sx_syinv);
    // One pool, costliest job first; a lone job keeps its inner limb loops parallel.
    std::stable_sort(jobs.begin(), jobs.end(), [](const KeyJob& a, const KeyJob& b) { return a.cost > b.cost; });
    #pragma omp parallel for schedule(dynamic, 1) if (jobs.size() > 1)
    for (size_t j = 0; j < jobs.size(); ++j) jobs[j].run();
    return keys;
}

}  // namespace

GLHostContext::GLHostContext(GLParams&& params)
    : params(std::move(params)),
      perm_5powers_to_linear(build_perm_5powers_to_linear(this->params.getN())),
      gl_fft_plan(make_gl_fft_plan(this->params.getN())),
      gl_rader_fft_plan(generate_rader_fft_plan(this->params.getP())) {
    // One active OpenMP level: key families share one team; inner loops run serially.
    omp_set_max_active_levels(1);
    const GLParams& p = this->params;
    const auto [dense, sparse] = sample_secrets(p);
    bases = build_bases(p);
    rotations = build_rotation_tables(p, bases, gl_rader_fft_plan);
    secrets = {build_secret_evals(p, bases, dense, true), build_secret_evals(p, bases, sparse, false)};
    keys = generate_eval_keys(*this);
}

GLHostContext::GLHostContext(const GLParamsConfig& config) : GLHostContext(GLParams(config)) {}

// gl_encode's matmul form stores N input^H, so the builder feeds conj(D)^T / N times transform_scale.
const GLEncoding& GLHostContext::cached_x_plaintext(XPlaintextKind kind, const XPlaintextKey& key,
                                                    std::span<const GLSplitModulusInfo> splits) const {
    const long double scale = std::get<1>(key);
    const long double transform_scale = std::get<2>(key);
    auto& cache = x_plaintext_cache[static_cast<size_t>(kind)];
    std::lock_guard<std::recursive_mutex> lazy_lock(lazy_cache_mutex);
    if (auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }
    const size_t n = params.getN();
    const Matrix dft =
        gl_x_dft_matrix(*this, kind == XPlaintextKind::StCForward, static_cast<double>(n));
    Matrix matmul_input(n, MyVector<Complex>(n, Complex(0.0, 0.0)));
    const Complex inv_n(1.0 / static_cast<double>(n), 0.0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            matmul_input[j][i] = std::conj(dft[i][j]) * inv_n * static_cast<double>(transform_scale);
        }
    }
    auto built = gl_encode_wconst_x_matmul_evalw_custom_basis(*this, matmul_input, splits, scale);
    return cache.emplace(key, std::move(built)).first->second;
}

const GLEncoding& GLHostContext::get_stc_x_forward_left_plaintext_evalw(size_t level, long double scale) const {
    return cached_x_plaintext(XPlaintextKind::StCForward, {level, scale, 1.0L}, std::span(bases.q.splits).first(level + 1));
}

const GLEncoding& GLHostContext::get_cts_x_inverse_left_plaintext_evalw(
    size_t level, long double scale, long double transform_scale) const {
    return cached_x_plaintext(XPlaintextKind::CtSInverse, {level, scale, transform_scale},
                              std::span(bases.q.splits).first(level + 1));
}

// The same clear matrix, scale and rounding as the Q-basis builder, so the exact division by the side product holds.
const GLEncoding& GLHostContext::get_cts_x_inverse_left_plaintext_evalw_side(
    size_t side_count, long double scale, long double transform_scale) const {
    throw_if(side_count == 0 || bases.p.splits.size() < side_count,
             "gl_context: not enough aux P primes for the QP cts X-left side block");
    return cached_x_plaintext(XPlaintextKind::CtSInverseSide, {side_count, scale, transform_scale},
                              std::span(bases.p.splits).first(side_count));
}
