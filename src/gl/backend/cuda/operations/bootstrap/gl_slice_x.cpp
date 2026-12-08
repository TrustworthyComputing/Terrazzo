#include "operations/bootstrap/gl_device_bootstrap_transforms.hpp"
#include "operations/bootstrap/gl_slice_x_kernels.hpp"
#include "operations/keyswitch/gl_keyswitch_driver.hpp"
#include "operations/core/gl_device_ciphertext_shape.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "gl/encoding/gl_encoding.hpp"
#include "math/ntt.hpp"
#include "math/fft.hpp"
#include "math/elementwise/gl_elementwise.hpp"
#include <gmp.h>

namespace cuda_gl {
namespace {

Matrix gl_invert_matrix(const Matrix& matrix) {
    const size_t n = matrix.size(), width = 2 * n;
    MyVector<Complex> augmented(n * width, Complex(0.0, 0.0));
    for (size_t row = 0; row < n; ++row) {
        std::copy_n(matrix[row].begin(), n, augmented.data() + row * width);
        augmented[row * width + n + row] = Complex(1.0, 0.0);
    }
    for (size_t column = 0; column < n; ++column) {
        size_t pivot = column;
        for (size_t row = column + 1; row < n; ++row)
            if (std::abs(augmented[row * width + column]) > std::abs(augmented[pivot * width + column])) pivot = row;
        if (std::abs(augmented[pivot * width + column]) < 1.0e-14)
            throw std::runtime_error("gl_invert_matrix: the matrix is singular");
        if (pivot != column)
            for (size_t j = 0; j < width; ++j) std::swap(augmented[column * width + j], augmented[pivot * width + j]);
        const Complex scale = augmented[column * width + column];
        for (size_t j = 0; j < width; ++j) augmented[column * width + j] /= scale;
        for (size_t row = 0; row < n; ++row) {
            if (row == column) continue;
            const Complex factor = augmented[row * width + column];
            for (size_t j = 0; j < width; ++j) augmented[row * width + j] -= factor * augmented[column * width + j];
        }
    }
    Matrix out(n, MyVector<Complex>(n));
    for (size_t i = 0; i < n; ++i) std::copy_n(augmented.begin() + i * width + n, n, out[i].begin());
    return out;
}

MyVector<std::pair<int64_t, int64_t>> galois_x_coefficients(const GLHostContext& context, bool cts,
                                                           long double scale, double factor) {
    const size_t n = context.params.getN();
    const auto& fft = context.gl_fft_plan;
    const auto& perm = context.perm_5powers_to_linear;
    Matrix transform = gl_x_dft_matrix(context, true, 1.0);
    if (cts) transform = gl_invert_matrix(transform);
    MyVector<Complex> coefficients(n * n), line(n);
    for (size_t k = 0; k < n; ++k) {
        for (size_t x = 0; x < n; ++x) line[perm[x]] = std::conj(transform[x][(x + k) % n]) * factor;
        bit_reverse_permute_inplace(line, fft.bit_reverse);
        ifft_dif(line, fft.twiddle_ifft, fft.length, 1.0);
        for (size_t x = 0; x < n; ++x) coefficients[x * n + k] = line[x];
    }
    return gl_quantize_coefficients(coefficients, scale);
}

}  // namespace

std::unique_ptr<GLSliceXPlan> gl_device_make_slice_x(
    GLDeviceContext& ctx, bool cts, size_t level, long double scale, long double factor) {
    auto result = std::make_unique<GLSliceXPlan>();
    result->scale = scale;
    const size_t n = ctx.n();
    auto geom = gl_device_keyswitch_geometry(ctx, level, true);
    geom.p_limbs.resize(cts ? ctx.params().cts_aks_p_count + ctx.params().slice_x_p_count
                           : ctx.params().stc_transpose_p_count);
    if (!geom.key_limbs.empty()) geom.key_limbs.resize(geom.qp_count());
    geom.digits.clear();
    if (!cts) geom.digits.push_back(geom.q_limbs);
    result->driver = make_keyswitch_data(ctx.tables(), geom, ctx.scratch(), ctx.transient_budget(), 1, 1, false);
    auto& driver = *result->driver;
    (void)rational_rescale_constants(*driver.rational_rescale_cache, ctx.tables(), geom.q_limbs,
        driver.prepared->drop_tables, 0, 0, 0, 0, &driver.prepared->p_mod_q);
    seal_rational_rescale_constants(*driver.rational_rescale_cache);
    const auto rounded = galois_x_coefficients(ctx.host(), cts, scale, static_cast<double>(factor));
    // Deterministic key error bound 4 n N A E sum(||D_j||_1) / (P_K P_X) < 1/2.
    if (cts) {
        mpz_t needed, p;
        mpz_init_set_ui(needed, 0);
        mpz_init_set_ui(p, 1);
        for (auto [re, im] : rounded) {
            mpz_add_ui(needed, needed, std::abs(re));
            mpz_add_ui(needed, needed, std::abs(im));
        }
        const uint64_t a = ctx.entry_modulus() / 2;
        mpz_mul_ui(needed, needed, 8 * n * (2 * n * ctx.phi()) * 39);
        mpz_mul_ui(needed, needed, a);
        for (auto limb : geom.p_limbs) mpz_mul_ui(p, p, ctx.tables().modulus(limb));
        const bool ok = mpz_cmp(p, needed) > 0;
        mpz_clears(needed, p, nullptr);
        gl_device_require(ok, "slice X: auxiliary fails deterministic key-error budget");
    }
    const auto bit_reverse = build_bit_reverse_permutation(n);
    std::vector<int32_t> weights(geom.qp_count() * 2 * n * n);
    for (size_t z = 0; z < geom.qp_count(); ++z) {
        const size_t limb = geom.table_limb(z), main = geom.key_limb(z);
        const size_t qcount = ctx.params().getModuli().size();
        const auto& split = main < qcount ? ctx.host().bases.q.splits[main]
                                         : ctx.host().bases.p.splits[main - qcount];
        const auto& plan = main < qcount ? ctx.host().bases.q.plans[main]
                                        : ctx.host().bases.p.plans[main - qcount];
        GLPoly2D u(n, n), v(n, n);
        for (size_t i = 0; i < rounded.size(); ++i) std::tie(u.data[i], v.data[i]) = signed_to_split(rounded[i], split);
        gl_eval_x_pair_inplace(plan, u, v, true);
        const auto mont = ctx.tables().host_mont(limb);
        uint64_t direct = 1;
        const size_t pk = cts ? ctx.params().cts_aks_p_count : ctx.params().stc_transpose_p_count;
        for (size_t j = 0; j < pk; ++j)
            direct = naive_mul_mod_u64(direct, ctx.p_moduli()[j] % split.modulus, split.modulus);
        if (cts) direct = naive_mul_mod_u64(direct, mod_inverse(n, split.modulus), split.modulus);
        result->direct.push_back(gl_host_to_mont_centered(direct, mont));
        for (size_t part = 0; part < 2; ++part) {
            const auto& poly = part ? v : u;
            const uint64_t dst = part ? plan.x_minus_twist_root : plan.x_plus_twist_root;
            const uint64_t src = part ? plan.x_plus_twist_root : plan.x_minus_twist_root;
            for (size_t j = 0; j < n; ++j) for (size_t x = 0; x < n; ++x) {
                auto w = poly.data[x * n + j];
                // Exact integer cancellation of the shared AKS bank's 1/n.
                if (cts) w = naive_mul_mod_u64(w, n, split.modulus);
                weights[((z * 2 + part) * n + j) * n + x] = gl_host_to_mont_centered(w, mont);
            }
            const auto& slots = ctx.host().rotations.diagonal_y_slots;
            for (size_t k = 0; k < n; ++k) {
                const auto map = gl_x_eval_dst_to_src_map(plan, 4 * n - (1 + 4 * k), dst, src, bit_reverse);
                for (size_t x = 0; x < n; ++x)
                    gl_device_require(map[x] == n - 1 - slots[(part * n + k) * n + x],
                                      "slice X: incompatible Galois slot map");
            }
        }
    }
    result->weights = gl_device_upload(weights.data(), weights.size() * sizeof(int32_t));
    return result;
}

void gl_device_slice_x_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLSliceXPlan& plan, bool cts) {
    auto& driver = *plan.driver;
    const auto& geom = driver.geometry;
    const size_t qc = geom.q_count(), qp = geom.qp_count();
    gl_device_require(ciphertext_extent(ct) == 1 && ct.level + 1 == qc, "slice X: invalid shape");
    const auto& key = ctx.bootstrap_transpose_key(cts);
    const auto* maps = ctx.bootstrap_transpose_driver(cts).diagonals;
    const size_t n = ctx.n(), phi = ctx.phi();
    {
        GLScratch memory(ctx.scratch(), driver.scratch_bytes);
        auto* base = memory.data();
        if (!cts) {
            GLKeyswitchSources sources;
            for (size_t z = 0; z < qc; ++z)
                sources.add(src(driver, base, 0, 0, z), src(driver, base, 0, 1, z), geom.table_limb(z),
                            ct.comps[1]->plane(z, 0), ct.comps[1]->plane(z, 1));
            sources.to_coeff(ctx.tables(), 1, false, nullptr);
            modup_limb_batch(driver, base, 0,
                            [&](size_t, size_t p, size_t i) { return src(driver, base, 0, p, i); }, nullptr);
            std::vector<GLLinearPlane> scale_b;
            for (size_t z = 0; z < qc; ++z) for (size_t part = 0; part < 2; ++part) {
                auto* plane = ct.comps[0]->plane(z, part);
                scale_b.push_back(gl_linear_plane(plane, plane, plan.direct[z], ctx.tables().smod(geom.table_limb(z)), false));
            }
            scale_b.push_back(gl_linear_plane(src(driver, base, 0, 0, 0), nullptr, 0,
                                              ctx.tables().smod(geom.table_limb(0)), false));
            launch_linear(scale_b, driver.elems, false);
        }
        std::vector<GLSliceXTarget> targets;
        GLModDownOperands ops{};
        for (size_t z = 0; z < qp; ++z) {
            for (size_t part = 0; part < 2; ++part) {
                targets.push_back({
                    cts || z < qc ? ct.comps[1]->plane(z, 1 - part) : dig(driver, base, 0, 1 - part, z),
                    cts || z < qc ? ct.comps[0]->plane(z, 1 - part) : src(driver, base, 0, 0, 0), key.plane(0, z, 0, part),
                    static_cast<const int32_t*>(plan.weights.get()) + (z * 2 + part) * n * n,
                    maps + part * n * n, acc(driver, base, part, z), acc(driver, base, 2 + part, z),
                    geom.table_limb(z), key.seed_element(0, z, part)});
            }
            for (size_t c = 0; c < 2; ++c) {
                ops[c].accumulator.push_back(acc(driver, base, 2 * c, z), acc(driver, base, 2 * c + 1, z));
                if (z < qc) {
                    ops[c].output.push_back(ct.comps[c]->plane(z, 0), ct.comps[c]->plane(z, 1));
                    ops[c].correction.push_back(conv(driver, base, 2 * c, z), conv(driver, base, 2 * c + 1, z));
                }
            }
        }
        launch_slice_x(targets.data(), targets.size(), keyswitch_seed_args(key), ctx.tables().device_limb_tables(),
                       n, phi);
        moddown_to_output(driver, ops, {}, GLDomain::EvalXW, 1, nullptr);
    }
    for (auto& c : ct.comps) c->truncate_limb_count(qc);
    ct.side_limb_count = ct.side_base_slot = 0;
    ct.set_state(GLDomain::EvalXW, ct.message_state);
    // A dense StC conjugates once; one more conjugation makes it linear.
    if (!cts) {
        gl_device_conjugate_evalxw_inplace(ctx, ct);
        gl_device_bootstrap_w_scale(ctx, ct, plan.scale);
    }
}
}  // namespace cuda_gl
