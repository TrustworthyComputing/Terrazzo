#include "gl_encoding.hpp"

#include <cerrno>
#include <cmath>
#include <stdexcept>
#include <tuple>

#include <sys/random.h>

#include "math/fft.hpp"
#include "math/modarith.hpp"

using uint128_t = unsigned __int128;

namespace {

template <class Op>
void gl_clear_lines(MyVector<Complex>& v, size_t nx, size_t ny, size_t nw, int axis, Op op) {
    const size_t len = axis == 0 ? nx : (axis == 1 ? ny : nw);
    const size_t stride = axis == 0 ? ny * nw : (axis == 1 ? nw : 1);
    const size_t lines = v.size() / len;
    #pragma omp parallel for
    for (size_t index = 0; index < lines; ++index) {
        thread_local MyVector<Complex> line;
        line.resize(len);
        const size_t base = (index / stride) * len * stride + index % stride;
        for (size_t i = 0; i < len; ++i) line[i] = v[base + i * stride];
        op(line);
        for (size_t i = 0; i < len; ++i) v[base + i * stride] = line[i];
    }
}

// cdf[x - 1] = P(0 < X <= x) and p0 = P(X = 0) at sigma.
struct GaussianSampler {
    double sigma = 0.0, p0 = 0.0;
    std::vector<double> cdf;
    std::mt19937_64 generator{[] {
        std::random_device rd;
        std::seed_seq seed{rd(), rd(), rd(), rd(), rd(), rd(), rd(), rd()};
        return std::mt19937_64(seed);
    }()};

    void set(double s) {
        if (!(s > 0.0) || !std::isfinite(s)) throw std::invalid_argument("gl_sample_split_noise: invalid sigma");
        sigma = s;
        cdf.resize(static_cast<size_t>(std::ceil(s * kGlGaussianTail)));
        double weight = 0.0;
        for (size_t x = 1; x <= cdf.size(); ++x)
            cdf[x - 1] = weight += std::exp(-(static_cast<double>(x * x) / (2.0 * s * s)));
        p0 = 1.0 / (2.0 * weight + 1.0);
        for (double& c : cdf) c *= p0;
    }
    // u uniform on [-1/2, 1/2): |u| <= p0 / 2 is 0, else sign(u) times the first x whose cumulative mass covers |u| -
    // p0 / 2.
    int64_t draw() {
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(generator) - 0.5;
        const double tail = std::abs(u) - p0 / 2.0;
        if (tail <= 0.0) return 0;
        const auto it = std::lower_bound(cdf.begin(), cdf.end(), tail);
        if (it == cdf.end()) throw std::runtime_error("gl_sample_split_noise: a sample beyond the support");
        const int64_t x = it - cdf.begin() + 1;
        return u > 0.0 ? x : -x;
    }
};

// Q limbs [0, count) whose product with 2^sprout_bits fits 128 bits.
size_t crt_prefix(const GLHostContext& context, size_t units, size_t sprout_bits) {
    uint128_t product = uint128_t{1} << sprout_bits;
    size_t limbs = 0;
    for (const auto& split : context.bases.q.splits) {
        if (limbs == units || product > ~uint128_t{0} / split.modulus) break;
        product *= split.modulus, ++limbs;
    }
    return limbs;
}

// b += a s on one Y slice of decrypt slot s (Q limbs [0, limbs), then the shadows), then to the coefficient domain.
void phase_slice(const GLHostContext& context, size_t limbs, size_t s, GLPoly2D& b_u, GLPoly2D& b_v, const GLPoly2D& a_u,
                 const GLPoly2D& a_v) {
    const bool shadow = s >= limbs;
    const GLBasis& basis = shadow ? context.bases.sprout : context.bases.q;
    const size_t limb = shadow ? s - limbs : s;
    gl_add_secret_product(b_u, b_v, a_u, a_v, (shadow ? context.secrets.dense.sprout : context.secrets.dense.q)[limb],
                          basis.splits[limb]);
    gl_transform_slice_domain_inplace(basis.plans[limb], b_u, b_v, GLDomain::EvalXW, GLDomain::Coeff);
}

// The (x, y, w) clear coefficients of Y slices [0, ys) of the phase planes(s, y) / scale: the centered CRT over Q
// limbs [0, limbs) and, with shadows, the sprout they fold into (coprime to every odd limb).
template <class Planes>
MyVector<Complex> crt_decode(const GLHostContext& context, size_t limbs, size_t shadows, size_t ys, size_t sprout_bits,
                             long double scale, Planes&& planes) {
    const auto& splits = context.bases.q.splits;
    const auto& shadow_splits = context.bases.sprout.splits;
    const size_t n = context.params.getN(), phi = context.params.getPhi(), row = n * phi, count = ys * row;
    if (shadows == 0) sprout_bits = 0;
    std::array<MyVector<int32_t>, 2> sprout{MyVector<int32_t>(shadows ? count : 0), MyVector<int32_t>(shadows ? count : 0)};
    #pragma omp parallel for
    for (size_t r = 0; r < (shadows ? ys * n : 0); ++r)
        gl_fold_shadows(shadow_splits, sprout_bits, phi, [&](size_t j, size_t w) {
            const auto [u, v] = planes(limbs + j, r / n);
            return split_to_real_imag(u[r % n * phi + w], v[r % n * phi + w], shadow_splits[j]);
        }, sprout[0].data() + r * phi, sprout[1].data() + r * phi);
    uint128_t product = uint128_t{1} << sprout_bits;
    for (size_t i = 0; i < limbs; ++i) product *= splits[i].modulus;
    MyVector<uint128_t> hat(limbs);
    MyVector<uint32_t> hat_inv(limbs), hat_inv_shoup(limbs);
    for (size_t i = 0; i < limbs; ++i) {
        const uint64_t q = splits[i].modulus;
        hat[i] = product / q;
        hat_inv[i] = static_cast<uint32_t>(mod_inverse(static_cast<uint64_t>(hat[i] % q), q));
        hat_inv_shoup[i] = compute_shoup_u32(hat_inv[i], static_cast<uint32_t>(q));
    }
    const uint64_t mask = (uint64_t{1} << sprout_bits) - 1;
    const uint128_t sprout_hat = product >> sprout_bits;
    const uint64_t sprout_hat_inv = sprout_bits ? inverse_mod_pow2(static_cast<uint64_t>(sprout_hat) & mask, sprout_bits) : 0;
    const auto centered = [&](uint128_t a) {
        return a > product / 2 ? -static_cast<long double>(product - a) : static_cast<long double>(a);
    };
    MyVector<Complex> clear(count);
#pragma omp parallel for schedule(static) if (count > 4096)
    for (size_t j = 0; j < count; ++j) {
        const size_t y = j / row, k = j % row;
        // The masked sprout digit is below 2^sprout_bits, so digit (product / 2^sprout_bits) fits in uint128_t.
        uint128_t acc[2] = {0, 0};
        for (size_t part = 0; sprout_bits && part < 2; ++part)
            acc[part] = static_cast<uint128_t>((static_cast<uint64_t>(int64_t{sprout[part][j]}) * sprout_hat_inv) & mask) *
                        sprout_hat;
        for (size_t i = 0; i < limbs; ++i) {
            const auto [u, v] = planes(i, y);
            const auto [re, im] = split_to_real_imag(u[k], v[k], splits[i]);
            for (const auto& [a, residue] : {std::pair{&acc[0], re}, std::pair{&acc[1], im}}) {
                const uint128_t term = static_cast<uint128_t>(mul_mod_shoup_u32(static_cast<uint32_t>(residue), hat_inv[i],
                                                                                 hat_inv_shoup[i],
                                                                                 static_cast<uint32_t>(splits[i].modulus))) *
                                       hat[i];
                const uint128_t remaining = product - *a;
                *a = term >= remaining ? term - remaining : *a + term;
            }
        }
        clear[(k / phi * ys + y) * phi + k % phi] =
            Complex(static_cast<double>(centered(acc[0]) / scale), static_cast<double>(centered(acc[1]) / scale));
    }
    return clear;
}

}  // namespace

std::pair<MyVector<int64_t>, MyVector<int64_t>> gl_sample_split_noise(size_t coeff_count, double sigma) {
    MyVector<int64_t> real_noise(coeff_count), imag_noise(coeff_count);
    constexpr size_t kNoiseChunk = 1u << 16;
    #pragma omp parallel for
    for (size_t chunk = 0; chunk < (coeff_count + kNoiseChunk - 1) / kNoiseChunk; ++chunk) {
        static thread_local GaussianSampler sampler;
        if (sampler.sigma != sigma) sampler.set(sigma);
        for (size_t i = chunk * kNoiseChunk; i < std::min((chunk + 1) * kNoiseChunk, coeff_count); ++i)
            real_noise[i] = sampler.draw(), imag_noise[i] = sampler.draw();
    }
    return {std::move(real_noise), std::move(imag_noise)};
}

MyVector<Complex> gl_encode_clear_coefficients(const GLHostContext& context, const MyVector<Matrix>& input,
                                               GLMessageEncodingState state) {
    const size_t n = context.params.getN(), phi = context.params.getPhi();
    throw_if(input.size() != phi, "GL encoding expects exactly phi(p) matrices");
    for (const auto& matrix : input) {
        throw_if(matrix.size() != n, "Input matrix row count must match n");
        const size_t columns = matrix.front().size();
        throw_if(columns != n && columns != 1, "Input matrix column count must match n or be 1");
        for (const auto& row : matrix) throw_if(row.size() != columns, "Input matrix rows must have a uniform column count");
    }
    const auto& perm = context.perm_5powers_to_linear;
    MyVector<Complex> values(n * n * phi);
    #pragma omp parallel for
    for (size_t ell = 0; ell < phi; ++ell) {
        const Matrix& matrix = input[ell];
        const bool row_replicated_vector = matrix[0].size() == 1;
        for (size_t j = 0; j < n; ++j)
            for (size_t k = 0; k < n; ++k)
                values[((state.x_eval ? perm[j] : j) * n + (state.y_eval ? perm[k] : k)) * phi + ell] =
                    row_replicated_vector ? matrix[k][0] : matrix[j][k];
    }
    gl_clear_inverse(context, values, n, phi, state);
    return values;
}

MyVector<Complex> gl_encode_matmul_clear_coefficients(const GLHostContext& context, std::span<const Matrix> input) {
    const size_t n = context.params.getN(), slots = input.size();
    throw_if(slots != 1 && slots != context.params.getPhi(),
             "gl_encode_matmul: expected one shared matrix or one per uint32_t slot");
    for (const auto& matrix : input) {
        throw_if(matrix.size() != n, "gl_encode_matmul: input matrix row count must match n");
        for (const auto& row : matrix) throw_if(row.size() != n, "gl_encode_matmul: input matrix column count must match n");
    }
    const auto& perm = context.perm_5powers_to_linear;
    MyVector<Complex> values(n * n * slots);
    #pragma omp parallel for
    for (size_t ell = 0; ell < slots; ++ell)
        for (size_t j = 0; j < n; ++j)
            for (size_t k = 0; k < n; ++k)
                values[(perm[j] * n + perm[k]) * slots + ell] = static_cast<double>(n) * std::conj(input[ell][k][j]);
    gl_clear_inverse(context, values, n, slots,
                     slots == 1 ? GLMessageEncodingState::yx_only() : GLMessageEncodingState::xyw());
    return values;
}

// A W-constant matrix makes the clear W inverse FFT a delta at W^0. Slice b holds the swapped halves of row X^-b,
// twisted by -i (u) and i (v) off b = 0.
GLEncoding gl_encode_wconst_x_matmul_evalw_custom_basis(const GLHostContext& context, const Matrix& slot_matrix,
                                                        std::span<const GLSplitModulusInfo> splits, long double scale) {
    const size_t n = context.params.getN();
    const auto rounded =
        gl_quantize_coefficients(gl_encode_matmul_clear_coefficients(context, std::span(&slot_matrix, 1)), scale);
    GLEncoding out;
    for (size_t limb = 0; limb < splits.size(); ++limb) out.emplace_back(n, 1, false);
    #pragma omp parallel for collapse(2)
    for (size_t limb = 0; limb < splits.size(); ++limb)
        for (size_t b = 0; b < n; ++b) {
            const GLSplitModulusInfo& split = splits[limb];
            const uint32_t q = static_cast<uint32_t>(split.modulus), root = static_cast<uint32_t>(split.i_root);
            for (size_t a = 0; a < n; ++a) {
                const auto [first, second] = signed_to_split(rounded[(b == 0 ? 0 : n - b) * n + a], split);
                uint32_t u = static_cast<uint32_t>(second), v = static_cast<uint32_t>(first);
                if (b != 0) {
                    u = mul_mod_shoup_u32(u, root, split.i_root_shoup, q);
                    u = u == 0 ? 0 : q - u;
                    v = mul_mod_shoup_u32(v, root, split.i_root_shoup, q);
                }
                out[limb].u_slices[b].data[a] = u, out[limb].v_slices[b].data[a] = v;
            }
        }
    return out;
}

std::array<MyVector<GLPoly3D>, 2> gl_encrypt(const GLHostContext& context, const MyVector<Matrix>& input,
                                             GLMessageEncodingState state, long double scale, size_t units,
                                             size_t sprout_bits, uint64_t seed) {
    const GLParams& params = context.params;
    const size_t n = params.getN(), phi = params.getPhi(), row = n * phi;
    const GLBasis& q = context.bases.q;
    const GLBasis& sprout = context.bases.sprout;
    const size_t shadows = sprout_bits ? sprout.splits.size() : 0;
    throw_if(context.secrets.dense.q.size() < units || (sprout_bits && (sprout_bits >= 31 || shadows < 2)),
             "gl_encrypt: the context has no secret for these limbs or no shadow basis for the sprout");
    auto m_plus_e = gl_quantize_coefficients(gl_encode_clear_coefficients(context, input, state), scale);
    // Not a structured binding: clang 18 crashes when an OpenMP region below captures one.
    const std::pair<MyVector<int64_t>, MyVector<int64_t>> noise =
        gl_sample_split_noise(m_plus_e.size(), params.getNoiseStddev());
    for (size_t k = 0; k < m_plus_e.size(); ++k) m_plus_e[k].first += noise.first[k], m_plus_e[k].second += noise.second[k];
    std::mt19937_64 gen = seed != 0 ? std::mt19937_64(seed) : gl_seeded_mt19937_64();
    MyVector<uint64_t> a_seeds(units);
    for (uint64_t& a_seed : a_seeds) a_seed = std::mt19937_64(gen())();
    // The sprout's a, uniform mod 2^sprout_bits, is centered below every shadow.
    std::array<MyVector<int32_t>, 2> sprout_a{MyVector<int32_t>(shadows ? n * row : 0), MyVector<int32_t>(shadows ? n * row : 0)};
    if (shadows) gl_sample_packed_uniform(gl_sprout_seed(seed), sprout_bits, sprout_a[0].data(), sprout_a[1].data(), n * row);
    std::array<MyVector<GLPoly3D>, 2> ba;
    for (auto& polys : ba)
        for (size_t i = 0; i < units + shadows; ++i) polys.emplace_back(n, phi, false);
    #pragma omp parallel for
    for (size_t y = 0; y < n; ++y) {
        thread_local MyVector<int64_t> re, im;
        thread_local MyVector<int32_t> fold_re, fold_im;
        re.resize(row), im.resize(row);
        for (size_t x = 0; x < n; ++x)
            for (size_t w = 0; w < phi; ++w) std::tie(re[x * phi + w], im[x * phi + w]) = m_plus_e[(x * n + y) * phi + w];
        for (size_t i = 0; i < units + shadows; ++i) {
            const bool shadow = i >= units;
            const size_t limb = shadow ? i - units : i;
            const GLBasis& basis = shadow ? sprout : q;
            GLPoly2D &b_u = ba[0][i].u_slices[y], &b_v = ba[0][i].v_slices[y];
            GLPoly2D &a_u = ba[1][i].u_slices[y], &a_v = ba[1][i].v_slices[y];
            if (i == units)
                for (size_t k = 0; k < row; ++k)
                    re[k] = gl_sprout_center(re[k], sprout_bits), im[k] = gl_sprout_center(im[k], sprout_bits);
            signed_to_split_n(re.data(), im.data(), b_u.data.data(), b_v.data.data(), row, basis.splits[limb]);
            gl_transform_slice_domain_inplace(basis.plans[limb], b_u, b_v, GLDomain::Coeff, GLDomain::EvalXW);
            if (shadow) {
                signed_to_split_n(sprout_a[0].data() + y * row, sprout_a[1].data() + y * row, a_u.data.data(),
                                  a_v.data.data(), row, basis.splits[limb]);
                gl_transform_slice_domain_inplace(basis.plans[limb], a_u, a_v, GLDomain::Coeff, GLDomain::EvalXW);
            } else {
                std::mt19937_64 slice_gen(a_seeds[i] ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(y + 1)));
                std::uniform_int_distribution<uint64_t> uniform(0, basis.splits[limb].modulus - 1);
                for (size_t k = 0; k < row; ++k) {
                    a_u.data[k] = static_cast<uint32_t>(uniform(slice_gen));
                    a_v.data[k] = static_cast<uint32_t>(uniform(slice_gen));
                }
            }
            gl_add_secret_product(b_u, b_v, a_u, a_v, (shadow ? context.secrets.dense.sprout : context.secrets.dense.q)[limb],
                                  basis.splits[limb], /*subtract=*/true);
        }
        if (!shadows) continue;
        // The shadows of b fold into one sprout mod 2^sprout_bits, lifted back to every shadow.
        fold_re.resize(row), fold_im.resize(row);
        for (size_t j = 0; j < shadows; ++j)
            gl_transform_slice_domain_inplace(sprout.plans[j], ba[0][units + j].u_slices[y], ba[0][units + j].v_slices[y],
                                              GLDomain::EvalXW, GLDomain::Coeff);
        gl_fold_shadows(sprout.splits, sprout_bits, row, [&](size_t j, size_t k) {
            return split_to_real_imag(ba[0][units + j].u_slices[y].data[k], ba[0][units + j].v_slices[y].data[k],
                                      sprout.splits[j]);
        }, fold_re.data(), fold_im.data());
        for (size_t j = 0; j < shadows; ++j) {
            GLPoly2D &b_u = ba[0][units + j].u_slices[y], &b_v = ba[0][units + j].v_slices[y];
            signed_to_split_n(fold_re.data(), fold_im.data(), b_u.data.data(), b_v.data.data(), row, sprout.splits[j]);
            gl_transform_slice_domain_inplace(sprout.plans[j], b_u, b_v, GLDomain::Coeff, GLDomain::EvalXW);
        }
    }
    return ba;
}

MyVector<Matrix> gl_decrypt(const GLHostContext& context, const MyVector<MyVector<GLPoly3D>>& polys, size_t units,
                            size_t shadows, long double scale, GLDomain domain, GLMessageEncodingState state,
                            size_t sprout_bits) {
    if (sprout_bits == 0) shadows = 0;
    const size_t n = context.params.getN(), phi = context.params.getPhi();
    const size_t limbs = crt_prefix(context, units, sprout_bits), slots = limbs + shadows;
    throw_if(polys.size() != 2 || units == 0 || polys[0].size() < units + shadows || polys[1].size() < units + shadows ||
                 context.bases.sprout.splits.size() < shadows,
             "gl_decrypt: expected a two-component ciphertext over its unit and shadow limbs");
    // The secret is constant along Y, so b + a s also holds after the Y transform; both halves move to EvalXW.
    std::array<MyVector<GLPoly3D>, 2> ct;
    MyVector<const GLNTTPlan*> plans;
    MyVector<GLPoly3D*> all;
    for (size_t c = 0; c < 2; ++c)
        for (size_t s = 0; s < slots; ++s) ct[c].push_back(polys[c][s < limbs ? s : units + s - limbs]);
    for (size_t c = 0; c < 2; ++c)
        for (size_t s = 0; s < slots; ++s)
            all.push_back(&ct[c][s]),
                plans.push_back(s < limbs ? &context.bases.q.plans[s] : &context.bases.sprout.plans[s - limbs]);
    gl_transform_poly3d_batch_domain_inplace(plans, all, domain, GLDomain::EvalXW);
    #pragma omp parallel for
    for (size_t task = 0; task < n * slots; ++task) {
        const size_t y = task / slots, s = task % slots;
        phase_slice(context, limbs, s, ct[0][s].u_slices[y], ct[0][s].v_slices[y], ct[1][s].u_slices[y],
                    ct[1][s].v_slices[y]);
    }
    MyVector<Complex> clear = crt_decode(context, limbs, shadows, n, sprout_bits, scale, [&](size_t s, size_t y) {
        return std::pair{ct[0][s].u_slices[y].data.data(), ct[0][s].v_slices[y].data.data()};
    });
    gl_clear_forward(context, clear, n, phi, state);
    const auto& perm = context.perm_5powers_to_linear;
    MyVector<Matrix> matrices(phi, Matrix(n, MyVector<Complex>(n)));
    #pragma omp parallel for
    for (size_t ell = 0; ell < phi; ++ell)
        for (size_t j = 0; j < n; ++j)
            for (size_t k = 0; k < n; ++k)
                matrices[ell][j][k] = clear[((state.x_eval ? perm[j] : j) * n + (state.y_eval ? perm[k] : k)) * phi + ell];
    return matrices;
}

MyVector<Complex> gl_decrypt_slice(const GLHostContext& context, const GLHostSliceCiphertext& slice) {
    const auto& splits = context.bases.q.splits;
    const size_t n = context.params.getN(), phi = context.params.getPhi(), units = slice.q_limb_count;
    const size_t sprout_bits = slice.shadow_limb_count > 0 ? slice.sprout_bits : 0;
    const size_t shadows = sprout_bits > 0 ? slice.shadow_limb_count : 0;
    const size_t limbs = crt_prefix(context, units, sprout_bits);
    throw_if(slice.polys.size() != 2 || units == 0 || gl_domain_has_y_eval(slice.domain) ||
                 slice.message_encoding_state.y_eval || !std::isfinite(slice.scale) || slice.scale <= 0 ||
                 slice.moduli.size() < units || units > splits.size() || context.bases.sprout.splits.size() < shadows ||
                 !std::equal(slice.moduli.begin(), slice.moduli.begin() + units, context.params.getModuli().begin()),
             "gl_decrypt_slice: expected a valid two-component Q slice without Y eval");
    for (const auto& component : slice.polys) {
        throw_if(component.size() != units + slice.shadow_limb_count, "gl_decrypt_slice: slice limb count mismatch");
        for (const auto& poly : component)
            throw_if(poly.size() != n * phi || poly.v.size() != n * phi, "gl_decrypt_slice: slice shape mismatch");
    }
    std::array<MyVector<GLSplitPoly2D>, 2> ct;
    for (size_t c = 0; c < 2; ++c)
        for (size_t s = 0; s < limbs + shadows; ++s) ct[c].push_back(slice.polys[c][s < limbs ? s : units + s - limbs]);
    #pragma omp parallel for
    for (size_t s = 0; s < limbs + shadows; ++s) {
        const GLNTTPlan& plan = s < limbs ? context.bases.q.plans[s] : context.bases.sprout.plans[s - limbs];
        for (GLSplitPoly2D* p : {&ct[0][s], &ct[1][s]})
            gl_transform_slice_domain_inplace(plan, p->u, p->v, slice.domain, GLDomain::EvalXW);
        phase_slice(context, limbs, s, ct[0][s].u, ct[0][s].v, ct[1][s].u, ct[1][s].v);
    }
    const long double scale = slice.exact_scale.configured ? slice.exact_scale.value() : slice.scale;
    MyVector<Complex> clear = crt_decode(context, limbs, shadows, 1, sprout_bits, scale, [&](size_t s, size_t) {
        return std::pair{ct[0][s].u.data.data(), ct[0][s].v.data.data()};
    });
    gl_clear_forward(context, clear, 1, phi, slice.message_encoding_state);
    const auto& perm = context.perm_5powers_to_linear;
    MyVector<Complex> output(n * phi);
    for (size_t x = 0; x < n; ++x)
        std::copy_n(clear.begin() + std::ptrdiff_t((slice.message_encoding_state.x_eval ? perm[x] : x) * phi), phi,
                    output.begin() + std::ptrdiff_t(x * phi));
    return output;
}

void gl_clear_inverse(const GLHostContext& context, MyVector<Complex>& v, size_t ny, size_t nw,
                      GLMessageEncodingState state) {
    const auto& fft = context.gl_fft_plan;
    const size_t nx = context.params.getN();
    const auto inverse_xy = [&](MyVector<Complex>& line) {
        bit_reverse_permute_inplace(line, fft.bit_reverse);
        ifft_dif(line, fft.twiddle_ifft, fft.length, 1.0);
    };
    if (state.x_eval) gl_clear_lines(v, nx, ny, nw, 0, inverse_xy);
    if (state.y_eval) gl_clear_lines(v, nx, ny, nw, 1, inverse_xy);
    const auto inverse_w = [&](MyVector<Complex>& line) { rader_fft_line(line.data(), context.gl_rader_fft_plan, true); };
    if (state.w_eval) gl_clear_lines(v, nx, ny, nw, 2, inverse_w);
}

void gl_clear_forward(const GLHostContext& context, MyVector<Complex>& v, size_t ny, size_t nw,
                      GLMessageEncodingState state) {
    const auto& fft = context.gl_fft_plan;
    const size_t nx = context.params.getN();
    const auto forward_xy = [&](MyVector<Complex>& line) {
        fft_dit(line, fft.twiddle_fft, fft.length);
        bit_reverse_permute_inplace(line, fft.bit_reverse);
    };
    const auto forward_w = [&](MyVector<Complex>& line) { rader_fft_line(line.data(), context.gl_rader_fft_plan, false); };
    if (state.w_eval) gl_clear_lines(v, nx, ny, nw, 2, forward_w);
    if (state.y_eval) gl_clear_lines(v, nx, ny, nw, 1, forward_xy);
    if (state.x_eval) gl_clear_lines(v, nx, ny, nw, 0, forward_xy);
}

Matrix gl_x_dft_matrix(const GLHostContext& context, bool forward, double scale) {
    const auto& plan = context.gl_fft_plan;
    const auto& perm = context.perm_5powers_to_linear;
    const size_t n = context.params.getN();
    return gl_linear_map_matrix(n, [&](MyVector<Complex>& line) {
        MyVector<Complex> out(n);
        if (forward) {
            fft_dit(line, plan.twiddle_fft, plan.length);
            bit_reverse_permute_inplace(line, plan.bit_reverse);
            for (size_t k = 0; k < n; ++k) out[k] = line[perm[k]] * scale;
        } else {
            for (size_t k = 0; k < n; ++k) out[perm[k]] = line[k];
            bit_reverse_permute_inplace(out, plan.bit_reverse);
            ifft_dif(out, plan.twiddle_ifft, plan.length, 1.0);
            for (auto& value : out) value *= scale;
        }
        line = std::move(out);
    });
}

void os_random_fill(void* out, size_t n) {
    auto* bytes = static_cast<uint8_t*>(out);
    for (size_t off = 0; off < n;) {
        const ssize_t r = ::getrandom(bytes + off, n - off, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) throw std::runtime_error("getrandom() failed");
        off += static_cast<size_t>(r);
    }
}

std::mt19937_64 gl_seeded_mt19937_64() {
    std::array<uint32_t, 16> words{};
    os_random_fill(words.data(), sizeof(words));
    std::seed_seq seq(words.begin(), words.end());
    return std::mt19937_64(seq);
}

void gl_add_secret_product(GLPoly2D& m_u, GLPoly2D& m_v, const GLPoly2D& a_u, const GLPoly2D& a_v,
                           const GLSplitSecretKeyEval& s, const GLSplitModulusInfo& split, bool subtract) {
    const uint32_t q = static_cast<uint32_t>(split.modulus);
    for (auto [m, a, w, w_shoup] : {std::tuple{&m_u, &a_u, s.u.data(), s.u_shoup.data()},
                                    std::tuple{&m_v, &a_v, s.v.data(), s.v_shoup.data()}})
        for (size_t i = 0; i < m->size(); ++i) {
            const uint32_t product = mul_mod_shoup_u32(a->data[i], w[i], w_shoup[i], q);
            m->data[i] = static_cast<uint32_t>(subtract ? sub_mod_q(m->data[i], product, q) : add_mod_q(m->data[i], product, q));
        }
}
