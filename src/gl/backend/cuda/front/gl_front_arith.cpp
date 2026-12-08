#include "front/gl_cuda_backend.hpp"
#include "gl/encoding/gl_encoding.hpp"
#include "operations/core/gl_device_y_permute.hpp"

#include <algorithm>
#include <bit>

namespace {

// Slices are xw: only two ciphertexts can differ in encoding state.
template <class Lhs, class Rhs>
void require_compatible(const GLContext& ctx, const Lhs& lhs, const Rhs& rhs, const char* who) {
    if constexpr (std::is_same_v<Lhs, GLCiphertext> && std::is_same_v<Rhs, GLCiphertext>)
        if (!(lhs.state() == rhs.state())) fail(std::string(who) + ": operands use different encoding states");
    require_table_scale(ctx, lhs, who);
    require_table_scale(ctx, rhs, who);
}

template <class Lhs, class Rhs>
const Rhs& align_levels(GLContext& ctx, Lhs& lhs, const Rhs& rhs, std::optional<Rhs>& scratch) {
    if (lhs.level() > rhs.level()) ctx.impl().modswitch(device(lhs), rhs.level());
    if (rhs.level() > lhs.level()) {
        scratch.emplace(ctx.impl().clone(rhs));
        ctx.impl().modswitch(device(*scratch), lhs.level());
        return *scratch;
    }
    return rhs;
}

// The ciphertext and slice twins of the front operations.
template <class Ct>
void add_sub(GLContext& ctx, Ct& lhs, const Ct& rhs, bool subtract) {
    require_compatible(ctx, lhs, rhs, subtract ? "gl_sub_inplace" : "gl_add_inplace");
    std::optional<Ct> scratch;
    ctx.impl().add_inplace(lhs, align_levels(ctx, lhs, rhs, scratch), subtract);
}

template <class Ct>
void plain_op(GLContext& ctx, Ct& ct, const GLPlaintext& pt, bool mul) {
    const char* who = mul ? "gl_mul_plain_inplace" : "gl_add_plain_inplace";
    if (pt.level() > ct.level()) fail(std::string(who) + ": the plaintext is above the ciphertext's level");
    if constexpr (std::is_same_v<Ct, GLCiphertext>)
        if (!(pt.state() == ct.state())) fail(std::string(who) + ": plaintext and ciphertext use different encoding states");
    require_table_scale(ctx, ct, who);
    if (ct.level() > pt.level()) ctx.impl().modswitch(device(ct), pt.level());
    if (mul) require_droppable(ct, who);
    GLDeviceCiphertext& c = device(ct);
    const GLDevicePlaintext& p = device(pt);
    ctx.impl().to_domain(c, p.domain);
    if (!mul) return cuda_gl::gl_device_add_plain_inplace(ctx.impl().ctx_, c, p);
    cuda_gl::gl_device_pmult_inplace(ctx.impl().ctx_, c, p);
    ctx.impl().rescale_down(c);
}

template <class Ct>
void mul_const(GLContext& ctx, Ct& ct, double constant) {
    require_droppable(ct, "gl_mul_const_inplace");
    require_table_scale(ctx, ct, "gl_mul_const_inplace");
    ctx.impl().mul_const(device(ct), constant);
}

template <class Ct>
void modswitch(GLContext& ctx, Ct& ct, size_t level) {
    if (level > ct.level()) fail("gl_modswitch_inplace: the target level is above the ciphertext");
    if (level != ct.level()) ctx.impl().modswitch(device(ct), level);
}

template <class Ct>
void rotate(GLContext& ctx, Ct& ct, int64_t step, bool w) {
    if (device(ct).domain == GLDomain::EvalW) ctx.impl().to_domain(device(ct), GLDomain::EvalXW);
    (w ? cuda_gl::gl_device_rotate_w_inplace : cuda_gl::gl_device_rotate_x_inplace)(ctx.impl().ctx_, device(ct), step);
}

}  // namespace

void gl_add_inplace(GLContext& ctx, GLCiphertext& lhs, const GLCiphertext& rhs) { add_sub(ctx, lhs, rhs, false); }
void gl_sub_inplace(GLContext& ctx, GLCiphertext& lhs, const GLCiphertext& rhs) { add_sub(ctx, lhs, rhs, true); }
void gl_add_inplace(GLContext& ctx, GLSliceCiphertext& lhs, const GLSliceCiphertext& rhs) { add_sub(ctx, lhs, rhs, false); }
void gl_sub_inplace(GLContext& ctx, GLSliceCiphertext& lhs, const GLSliceCiphertext& rhs) { add_sub(ctx, lhs, rhs, true); }
void gl_add_plain_inplace(GLContext& ctx, GLCiphertext& ct, const GLPlaintext& pt) { plain_op(ctx, ct, pt, false); }
void gl_mul_plain_inplace(GLContext& ctx, GLCiphertext& ct, const GLPlaintext& pt) { plain_op(ctx, ct, pt, true); }
void gl_add_plain_inplace(GLContext& ctx, GLSliceCiphertext& slice, const GLPlaintext& pt) { plain_op(ctx, slice, pt, false); }
void gl_mul_plain_inplace(GLContext& ctx, GLSliceCiphertext& slice, const GLPlaintext& pt) { plain_op(ctx, slice, pt, true); }
void gl_mul_const_inplace(GLContext& ctx, GLCiphertext& ct, double constant) { mul_const(ctx, ct, constant); }
void gl_mul_const_inplace(GLContext& ctx, GLSliceCiphertext& slice, double constant) { mul_const(ctx, slice, constant); }
void gl_modswitch_inplace(GLContext& ctx, GLCiphertext& ct, size_t level) { modswitch(ctx, ct, level); }
void gl_modswitch_inplace(GLContext& ctx, GLSliceCiphertext& slice, size_t level) { modswitch(ctx, slice, level); }
void gl_rotate_w_inplace(GLContext& ctx, GLCiphertext& ct, int64_t step) { rotate(ctx, ct, step, true); }
void gl_rotate_x_inplace(GLContext& ctx, GLCiphertext& ct, int64_t step) { rotate(ctx, ct, step, false); }
void gl_rotate_w_inplace(GLContext& ctx, GLSliceCiphertext& slice, int64_t step) { rotate(ctx, slice, step, true); }
void gl_rotate_x_inplace(GLContext& ctx, GLSliceCiphertext& slice, int64_t step) { rotate(ctx, slice, step, false); }
void gl_mul_i_inplace(GLContext& ctx, GLCiphertext& ct) { cuda_gl::gl_device_mul_i_inplace(ctx.impl().ctx_, device(ct)); }
void gl_mul_i_inplace(GLContext& ctx, GLSliceCiphertext& slice) { cuda_gl::gl_device_mul_i_inplace(ctx.impl().ctx_, device(slice)); }

void gl_add_const_inplace(GLContext& ctx, GLCiphertext& ct, double constant) {
    GLDeviceCiphertext& c = device(ct);
    const bool xw = c.message_state == GLMessageEncodingState::xw();
    const GLMessageEncodingState state = c.message_state;
    ctx.impl().to_domain(c, xw ? GLDomain::EvalXW : GLDomain::EvalXYW);
    if (!xw) c.set_state(GLDomain::EvalXW, GLMessageEncodingState::xw());
    cuda_gl::gl_device_add_real_constant_eval_xw_inplace(ctx.impl().ctx_, c, constant, c.scale);
    if (!xw) c.set_state(GLDomain::EvalXYW, state);
}

void gl_mul_inplace(GLContext& ctx, GLCiphertext& lhs, GLCiphertext& rhs, bool consume_rhs) {
    require_compatible(ctx, lhs, rhs, "gl_mul_inplace");
    if (&lhs == &rhs) fail("gl_mul_inplace: use gl_square_inplace for a ciphertext times itself");
    align_levels_mutable(ctx, lhs, rhs);
    require_droppable(lhs, "gl_mul_inplace");
    ctx.impl().mul_inplace(lhs, rhs, consume_rhs);
}

void gl_square_inplace(GLContext& ctx, GLCiphertext& ct) {
    require_droppable(ct, "gl_square_inplace");
    ctx.impl().mul_inplace(ct, ct, false);
}

void gl_mul_accumulate(GLContext& ctx, GLMulAccumulator& acc, const GLCiphertext& lhs, const GLCiphertext& rhs) {
    require_compatible(ctx, lhs, rhs, "gl_mul_accumulate");
    require_xw(lhs, "gl_mul_accumulate");
    require_droppable(lhs, "gl_mul_accumulate");
    if (lhs.level() != rhs.level() || (acc.partial && acc.partial->level() != lhs.level()))
        fail("gl_mul_accumulate: every term needs the same level");
    GLDeviceCiphertext& l = const_cast<GLDeviceCiphertext&>(device(lhs));  // domain moves only
    GLDeviceCiphertext& r = const_cast<GLDeviceCiphertext&>(device(rhs));
    ctx.impl().to_domain(l, GLDomain::EvalXW);
    ctx.impl().to_domain(r, GLDomain::EvalXW);
    GLDeviceCiphertext out = cuda_gl::gl_device_clone(ctx.impl().ctx_, l);
    cuda_gl::gl_device_mult_inplace(ctx.impl().ctx_, out, &lhs == &rhs ? out : r);
    GLCiphertext product = ctx.impl().wrap(std::move(out));
    if (acc.partial) ctx.impl().add_inplace(*acc.partial, product, false);
    else acc.partial.emplace(std::move(product));
}

GLSliceCiphertext gl_mul_finish_columns(GLContext& ctx, GLMulAccumulator&& acc) {
    if (!acc.partial) fail("gl_mul_finish_columns: nothing accumulated");
    GLSliceCiphertext out = ctx.impl().sum_columns(*std::exchange(acc.partial, std::nullopt));
    ctx.impl().relinearize(device(out));
    return out;
}

void gl_mul_integer_inplace(GLContext& ctx, GLCiphertext& ct, uint64_t k) {
    if (k == 0) fail("gl_mul_integer_inplace: the integer must be positive");
    ctx.impl().mul_integer(device(ct), k);
}

GLCiphertext gl_pcmm(GLContext& ctx, const GLCiphertext& ct, const GLIfftOperand& operand, double prefactor) {
    GLPcmmAccumulator acc;
    gl_pcmm_accumulate(ctx, acc, {{ct, operand, prefactor}});
    return gl_pcmm_finish(ctx, std::move(acc));
}

GLCiphertext gl_pcmm(GLContext& ctx, GLCiphertext&& ct, const GLIfftOperand& operand, double prefactor) {
    GLPcmmTerm term{ct, operand, prefactor};
    term.consume = true;
    GLPcmmAccumulator acc;
    gl_pcmm_accumulate(ctx, acc, {term});
    return gl_pcmm_finish(ctx, std::move(acc));
}

void gl_pcmm_accumulate(GLContext& ctx, GLPcmmAccumulator& acc, const std::vector<GLPcmmTerm>& terms) {
    if (terms.empty()) fail("gl_pcmm_accumulate: no terms");
    size_t level = acc.level;
    if (!acc.partial) {
        level = terms.front().ct.level();
        for (const auto& term : terms) level = std::min(level, term.ct.level());
    }
    const GLMessageEncodingState output = acc.partial ? acc.output : terms.front().operand.output();
    std::vector<std::optional<GLCiphertext>> scratch(terms.size());
    std::vector<const GLCiphertext*> cts;
    for (size_t k = 0; k < terms.size(); ++k) {
        const GLPcmmTerm& term = terms[k];
        if (!(std::isfinite(term.prefactor) && term.prefactor != 0.0))
            fail("gl_pcmm: the prefactor must be finite and nonzero");
        require_table_scale(ctx, term.ct, "gl_pcmm");
        if (!(term.operand.output() == output)) fail("gl_pcmm_accumulate: the operands give different layouts");
        if (!(term.ct.state() == term.operand.input()))
            fail("gl_pcmm: the ciphertext is not in the operand's input layout");
        if (term.ct.level() < level) fail("gl_pcmm_accumulate: an input is below the sum's level");
        if (term.ct.level() > level) {
            scratch[k].emplace(ctx.impl().clone(term.ct));
            ctx.impl().modswitch(device(*scratch[k]), level);
        }
        cts.push_back(scratch[k] ? &*scratch[k] : &term.ct);
    }
    require_droppable(*cts.front(), "gl_pcmm");
    // Per-W operands are rounded per use: residues would hold every layer's weights at several times their size.
    GLBackend& b = ctx.impl();
    std::optional<GLCiphertext>& partial = acc.partial;
    const long double scale = b.table(level);
    const auto input_domain = [&](size_t k) {
        return device(terms[k].operand).coefficient_basis ? GLDomain::EvalXW : GLDomain::EvalXYW;
    };
    std::vector<std::pair<GLDomain, GLMessageEncodingState>> keys;
    const auto key = [&](size_t k) { return std::pair{input_domain(k), device(*cts[k]).message_state}; };
    for (size_t k = 0; k < terms.size(); ++k)
        if (std::find(keys.begin(), keys.end(), key(k)) == keys.end()) keys.push_back(key(k));
    for (const auto& [domain, state] : keys) {
        std::vector<size_t> group;
        for (size_t k = 0; k < terms.size(); ++k)
            if (key(k) == std::pair{domain, state}) group.push_back(k);
        GLDeviceCiphertext* into = partial && device(*partial).domain == GLDomain::EvalXW &&
                                        device(*partial).message_state == state
                                    ? &device(*partial)
                                    : nullptr;
        std::stable_partition(group.begin(), group.end(), [&](size_t k) { return terms[k].prefactor > 0.0; });
        const bool all_negative = !into && terms[group.front()].prefactor < 0.0;
        GLDeviceCiphertext out;
        GLDeviceCiphertext& target = into ? *into : out;
        for (size_t i = 0; i < group.size(); ++i) {
            const GLPcmmTerm& term = terms[group[i]];
            GLDeviceCiphertext& source = const_cast<GLDeviceCiphertext&>(device(*cts[group[i]]));  // domain move only
            b.to_domain(source, GLDomain::EvalXW);
            const bool first = !into && i == 0;
            const bool subtract = !first && (term.prefactor < 0.0) != all_negative;
            const auto run = [&](const auto& operand) {
                if (first && term.consume && group.size() == 1) {
                    cuda_gl::gl_device_matmul(b.ctx_, source, source, operand);
                    target = std::move(source);
                    return;
                }
                if (first) return cuda_gl::gl_device_matmul(b.ctx_, target, source, operand);
                const long double label = source.scale * cuda_gl::gl_device_pcmm_operand_scale(operand);
                if (std::abs(target.scale / label - 1.0L) > 1e-12L) fail("PCMM sum terms are off one scale");
                target.scale = label;
                cuda_gl::gl_device_matmul_accumulate(b.ctx_, target, source, operand, subtract);
            };
            cuda_gl::GLDeviceBuffer expanded;
            run(b.device_ifft_operand(device(term.operand), scale, std::abs(term.prefactor), &expanded));
        }
        if (into) continue;
        if (all_negative) b.negate(out);
        if (!partial) {
            partial.emplace(b.wrap(std::move(out)));
            continue;
        }
        GLDeviceCiphertext& sum = device(*partial);
        b.to_domain(out, sum.domain);
        out.set_state(out.domain, sum.message_state);
        b.same_label(sum, out);
        cuda_gl::gl_device_add_inplace(b.ctx_, sum, out);
    }
    acc.level = level;
    acc.output = output;
}

GLCiphertext gl_pcmm_finish(GLContext& ctx, GLPcmmAccumulator&& acc) {
    if (!acc.partial) fail("gl_pcmm_finish: nothing accumulated");
    GLCiphertext out = std::move(*std::exchange(acc.partial, std::nullopt));
    GLDeviceCiphertext& sum = device(out);
    sum.set_state(sum.domain, acc.output);
    ctx.impl().rescale_down(sum);
    return out;
}

GLCiphertext gl_ccmm(GLContext& ctx, GLCiphertext& lhs, GLCiphertext& rhs, bool consume) {
    require_compatible(ctx, lhs, rhs, "gl_ccmm");
    if (consume && &lhs == &rhs) fail("gl_ccmm: a consuming product needs two distinct operands");
    if (&lhs != &rhs) align_levels_mutable(ctx, lhs, rhs);
    require_droppable(lhs, "gl_ccmm");
    // The ring product is U * V^H / n; n joins the prescale.
    GLBackend& b = ctx.impl();
    GLDeviceCiphertext& l = device(lhs);
    GLDeviceCiphertext& r = device(rhs);
    b.to_domain(l, GLDomain::EvalXW);
    if (r.domain != GLDomain::EvalW) b.to_domain(r, GLDomain::EvalXW);
    GLDeviceCiphertext out;
    cuda_gl::gl_device_ctct_matmul(b.ctx_, out, l, r, consume && &l != &r);
    const bool xw = b.is_xw(out);
    b.rescale_down(out, xw ? 1 : b.ctx_.n());
    if (!xw) out.scale /= static_cast<long double>(b.ctx_.n());
    else out.set_state(out.domain, GLMessageEncodingState::xyw());
    out.exact_scale = GLExactScale{};
    return b.wrap(std::move(out));
}

void gl_conjugate_inplace(GLContext& ctx, GLCiphertext& ct) {
    GLDeviceCiphertext& c = device(ct);
    if (c.message_state == GLMessageEncodingState::xw()) {
        ctx.impl().to_domain(c, GLDomain::EvalXW);
        cuda_gl::gl_device_conjugate_evalxw_inplace(ctx.impl().ctx_, c);
    } else {
        if (c.domain == GLDomain::EvalW) ctx.impl().to_domain(c, GLDomain::EvalXW);
        cuda_gl::gl_device_slotwise_conjugate_inplace(ctx.impl().ctx_, c);
    }
}

GLCiphertext gl_conjugate(GLContext& ctx, const GLCiphertext& ct) {
    GLCiphertext out = gl_clone(ctx, ct);
    gl_conjugate_inplace(ctx, out);
    return out;
}

void gl_conj_transpose_inplace(GLContext& ctx, GLCiphertext& ct) {
    cuda_gl::gl_device_conj_transpose_inplace(ctx.impl().ctx_, device(ct));
}

// Conjugate, then conjugate transpose: reuses the CCMM key instead of a transpose key.
void gl_transpose_inplace(GLContext& ctx, GLCiphertext& ct) {
    gl_conjugate_inplace(ctx, ct);
    gl_conj_transpose_inplace(ctx, ct);
}

// Y -> Y^(5^step): key-free, one gather in the current Y domain.
void gl_rotate_y_inplace(GLContext& ctx, GLCiphertext& ct, int64_t step) {
    if (!(ct.state() == GLMessageEncodingState::xyw()))
        fail("gl_rotate_y_inplace: column rotation needs an xyw message");
    GLBackend& b = ctx.impl();
    GLDeviceCiphertext& c = device(ct);
    if (c.side_limb_count != 0) fail("column rotation with live ModRaise side limbs");
    const size_t n = b.ctx_.n();
    const size_t k = static_cast<size_t>(gl_positive_mod(step, n));
    if (k == 0) return;
    const bool y_eval = gl_domain_has_y_eval(c.domain);
    const auto it = b.y_rotations_.find(k);
    if (it == b.y_rotations_.end()) fail("no Y rotation tables for this step");
    const GLBackend::YRotation& rot = it->second;
    std::vector<size_t> slots;
    for (size_t slot = 0; slot <= c.level; ++slot) slots.push_back(slot);
    for (size_t j = 0; j < c.shadow_slots; ++j) slots.push_back(c.shadow_base_slot + j);
    std::vector<cuda_gl::GLYPermutePlane> planes;
    for (auto& component : c.comps)
        for (size_t slot : slots) {
            const uint32_t table = b.ctx_.table_limb_of_slot(c, slot);
            for (size_t part = 0; part < 2; ++part) {
                const size_t at = rot.at(y_eval, table, part);
                planes.push_back({component->plane(slot, part), rot.lut.get() + at, rot.factor.get() + at,
                                  static_cast<int32_t>(b.ctx_.tables().modulus(table)), b.ctx_.tables().smod(table).q_inv});
            }
        }
    const size_t elems = c.comps.front()->plane_elems();
    cuda_gl::gl_device_permute_y_planes(planes, elems, n);
}

// 2a = z + conj(z), 2b = (conj(z) - z) i.
std::pair<GLCiphertext, GLCiphertext> gl_split_real(GLContext& ctx, const GLCiphertext& z, bool doubled) {
    if (!doubled && z.level() == 0) fail("gl_split_real: the 1/2 needs a level; use doubled");
    GLCiphertext a = gl_conjugate(ctx, z);
    GLCiphertext b = gl_clone(ctx, a);
    gl_sub_inplace(ctx, b, z);
    gl_mul_i_inplace(ctx, b);
    gl_add_inplace(ctx, a, z);
    if (!doubled) {
        gl_mul_const_inplace(ctx, a, 0.5);
        gl_mul_const_inplace(ctx, b, 0.5);
    }
    return {std::move(a), std::move(b)};
}

GLCiphertext gl_merge_real(GLContext& ctx, const GLCiphertext& a, const GLCiphertext& b) {
    GLCiphertext out = gl_clone(ctx, b);
    gl_mul_i_inplace(ctx, out);
    gl_add_inplace(ctx, out, a);
    return out;
}

void gl_y_cts_inplace(GLContext& ctx, GLCiphertext& ct) {
    require_droppable(ct, "gl_y_cts_inplace");
    if (!(ct.state() == GLMessageEncodingState::xw())) fail("gl_y_cts_inplace: needs an xw message");
    ctx.impl().y_dft_inplace(ct, true);
}

void gl_y_stc_inplace(GLContext& ctx, GLCiphertext& ct) {
    require_droppable(ct, "gl_y_stc_inplace");
    if (!(ct.state() == GLMessageEncodingState::xyw())) fail("gl_y_stc_inplace: needs an xyw message");
    ctx.impl().y_dft_inplace(ct, false);
}

GLSliceCiphertext gl_sum_columns(GLContext& ctx, const GLCiphertext& ct) {
    require_xw(ct, "gl_sum_columns");
    return ctx.impl().sum_columns(ct);
}

GLSliceCiphertext gl_extract_column(GLContext& ctx, const GLCiphertext& ct, size_t y) {
    require_xw(ct, "gl_extract_column");
    if (y >= ctx.params().getN()) fail("gl_extract_column: the column index is out of range");
    GLDeviceCiphertext& source = const_cast<GLDeviceCiphertext&>(device(ct));  // domain move only
    ctx.impl().to_domain(source, GLDomain::EvalXW);
    return ctx.impl().wrap_slice(cuda_gl::gl_device_copy_y_tile(ctx.impl().ctx_, source, y, false));
}

GLCiphertext gl_broadcast_columns(GLContext& ctx, const GLSliceCiphertext& slice) {
    return ctx.impl().wrap(cuda_gl::gl_device_broadcast_k1_eval_xw(ctx.impl().ctx_, device(slice)));
}

GLCiphertext gl_place_column(GLContext& ctx, const GLSliceCiphertext& slice, size_t y) {
    if (y >= ctx.params().getN()) fail("gl_place_column: the column is past the tile");
    return ctx.impl().wrap(cuda_gl::gl_device_copy_y_tile(ctx.impl().ctx_, device(slice), y, /*to_full=*/true));
}

MyVector<MyVector<Complex>> gl_decrypt(GLContext& ctx, const GLSliceCiphertext& slice) {
    if (!(device(slice).message_state == GLMessageEncodingState::xw())) fail("gl_decrypt: needs an xw slice");
    const auto values = gl_decrypt_slice(ctx.host(), ctx.impl().ctx_.download_y_slice(device(slice)));
    const size_t n = ctx.params().getN(), phi = ctx.params().getPhi();
    if (values.size() != n * phi) fail("gl_decrypt: invalid slice output shape");
    MyVector<MyVector<Complex>> out(phi, MyVector<Complex>(n));
    for (size_t w = 0; w < phi; ++w)
        for (size_t x = 0; x < n; ++x) out[w][x] = values[x * phi + w];
    return out;
}

GLSliceCiphertext gl_clone(GLContext& ctx, const GLSliceCiphertext& slice) {
    return ctx.impl().clone(slice);
}

void gl_add_const_inplace(GLContext& ctx, GLSliceCiphertext& slice, double constant) {
    cuda_gl::gl_device_add_real_constant_eval_xw_inplace(ctx.impl().ctx_, device(slice), constant, device(slice).scale);
}

void gl_mul_inplace(GLContext& ctx, GLSliceCiphertext& lhs, const GLSliceCiphertext& rhs) {
    require_compatible(ctx, lhs, rhs, "gl_mul_inplace");
    std::optional<GLSliceCiphertext> scratch;
    const GLSliceCiphertext& aligned = align_levels(ctx, lhs, rhs, scratch);
    require_droppable(lhs, "gl_mul_inplace");
    ctx.impl().plane_product(device(lhs), device(aligned));
}

void gl_square_inplace(GLContext& ctx, GLSliceCiphertext& slice) {
    require_droppable(slice, "gl_square_inplace");
    ctx.impl().plane_product(device(slice), device(slice));
}

void gl_conjugate_inplace(GLContext& ctx, GLSliceCiphertext& slice) {
    cuda_gl::gl_device_conjugate_evalxw_inplace(ctx.impl().ctx_, device(slice));
}

GLMatrix gl_stage_matrix(GLContext& ctx, std::span<const double> values, size_t rows, size_t cols,
                         const GLMatrixAxis& row, const GLMatrixAxis& col) {
    if (!rows || !cols || values.size() != rows * cols) fail("gl_stage_matrix: rows x cols values");
    for (const auto& [axis, size] : {std::pair{&row, rows}, std::pair{&col, cols}})
        if ((!axis->scale.empty() && axis->scale.size() != size) ||
            (!axis->signs.empty() && (!std::has_single_bit(axis->signs.size()) || size % axis->signs.size())))
            fail("gl_stage_matrix: one scale per index, a power-of-two run of signs dividing the axis");
    GLBackend& b = ctx.impl();
    auto m = std::make_shared<GLBackend::MatrixState>();
    m->rows = rows, m->cols = cols;
    m->host = cuda_gl::gl_device_pinned_host(m->bytes());
    auto* bits = static_cast<uint16_t*>(m->host.get());
#pragma omp parallel for
    for (size_t i = 0; i < values.size(); ++i) bits[i] = b.fp16_bits(values[i]);
    for (size_t axis = 0; axis < 2; ++axis) {
        const GLMatrixAxis& a = axis ? col : row;
        if (!a.scale.empty()) m->scale[axis] = b.upload(std::vector<float>(a.scale.begin(), a.scale.end()));
        if (!a.signs.empty())
            m->signs[axis] = b.upload(std::vector<float>(a.signs.begin(), a.signs.end())), m->width[axis] = a.signs.size();
    }
    return {m, rows, cols};
}

GLMatrix gl_matrix_rows(GLContext&, const GLMatrix& m, size_t first, size_t count) {
    if (!count || first + count > m.rows) fail("gl_matrix_rows: rows out of range");
    const auto& s = *static_cast<const GLBackend::MatrixState*>(m.state.get());
    if (s.signs[0] && first % s.width[0]) fail("gl_matrix_rows: whole runs of the row rotation");
    auto v = std::make_shared<GLBackend::MatrixState>(s);
    v->raw.reset(), v->ready.reset();
    v->rows = count;
    v->host = std::shared_ptr<void>(s.host, static_cast<uint16_t*>(s.host.get()) + first * s.cols);
    if (s.scale[0]) v->scale[0] = std::shared_ptr<void>(s.scale[0], static_cast<float*>(s.scale[0].get()) + first);
    return {v, count, m.cols};
}

void gl_prefetch(GLContext& ctx, const GLMatrix& m) { ctx.impl().prefetch_matrix(m.state.get()); }

GLColumnTable gl_prepare_columns(GLContext& ctx, const GLMatrixView& w, size_t columns, size_t babies,
                                 size_t in_slices, size_t out_slices, bool real_inputs) {
    const size_t n = ctx.params().getN();
    if (!columns || ctx.params().getPhi() % columns || !babies || n % babies || !in_slices || !out_slices)
        fail("gl_prepare_columns: columns dividing phi, babies n");
    if (n != 128) fail("gl_prepare_columns: n = 128");
    GLBackend& b = ctx.impl();
    (void)b.column_transform(columns);
    using State = GLBackend::ColumnState;
    auto s = std::make_shared<State>(State{.source = b.view(w),
                                           .columns = uint32_t(columns),
                                           .babies = uint32_t(babies),
                                           .in_slices = uint32_t(in_slices),
                                           .out_slices = uint32_t(out_slices),
                                           .real_inputs = real_inputs});
    const size_t plaintexts = out_slices * (n / babies) * columns * in_slices * (real_inputs ? 1 : 2) * babies;
    s->bytes = plaintexts * n * columns * sizeof(std::complex<float>);
    s->device = cuda_gl::gl_device_make_buffer(s->bytes, nullptr);
    b.build_columns(*s, s->device->get());
    return {s, plaintexts, columns};
}

void gl_prepare_blocks(GLContext& ctx, const GLMatrixView& w, size_t blocks, size_t babies, size_t in_tiles,
                       size_t out_tiles, bool real_inputs, bool real_outputs, GLMessageEncodingState input,
                       GLMessageEncodingState output, std::vector<GLIfftOperand>& p, std::vector<GLIfftOperand>& q) {
    require_layouts(input, output, "gl_prepare_blocks");
    GLBackend& b = ctx.impl();
    const size_t n = b.ctx_.n(), phi = b.ctx_.phi(), entries = n * n * blocks;
    if (n != 128 || blocks > cuda_gl::kMaxOperandBlocks || phi % blocks || !babies || blocks % babies)
        fail("gl_prepare_blocks: n = 128, at most kMaxOperandBlocks blocks dividing phi, babies dividing blocks");
    const bool coefficient_basis = input == GLMessageEncodingState::xw() && output == GLMessageEncodingState::xw();
    const bool paired = !real_inputs && !real_outputs;
    std::vector<uint16_t> slot_block(phi);
    for (size_t s = 0; s < phi; ++s) slot_block[s] = static_cast<uint16_t>(s / (phi / blocks));
    const std::shared_ptr<void> selectors = b.block_selectors(slot_block, blocks, coefficient_basis);
    const GLBackend::PcmmSides* sides = coefficient_basis ? nullptr : &b.pcmm_sides(input, output);
    cuda_gl::GLMonomial monomial[2];
    if (sides)
        monomial[sides->monomial_left ? 0 : 1] = {static_cast<const int32_t*>(sides->perm.get()),
                                                  static_cast<const double*>(sides->factor.get())};
    const GLBackend::ViewState v = b.view(w);
    const cudaStream_t stream = cudaStreamPerThread;
    const cuda_gl::GLDeviceBuffer folded = b.fold(*v.matrix);
    cuda_gl::GLDeviceBuffer matrices;
    if (sides) matrices = cuda_gl::gl_device_make_buffer(2 * entries * sizeof(Complex), stream);
    const auto operand = [&] {
        auto d = std::make_unique<GLDeviceIfftOperand>();
        d->bytes = 2 * entries * sizeof(float);
        d->payload = cuda_gl::gl_device_make_buffer(d->bytes, stream);
        d->selectors = selectors, d->blocks = uint32_t(blocks), d->per_w = true;
        d->coefficient_basis = coefficient_basis;
        return d;
    };
    p.clear(), q.clear();
    for (size_t k = 0; k < out_tiles; ++k)
        for (size_t j = 0; j < in_tiles; ++j)
            for (size_t g = 0; g < blocks / babies; ++g)
                for (size_t a = 0; a < babies; ++a) {
                    std::unique_ptr<GLDeviceIfftOperand> dp = operand(), dq = paired ? operand() : nullptr;
                    Complex* const mp = static_cast<Complex*>(matrices.get());
                    const auto build = [&](void* to_p, void* to_q, bool wide) {
                        cuda_gl::launch_blocked_operand(v.on(folded), to_p, to_q, wide, uint32_t(blocks),
                                                        uint32_t(babies), uint32_t(k), uint32_t(j), uint32_t(g),
                                                        uint32_t(a), real_inputs, monomial[0], monomial[1]);
                    };
                    if (!sides) build(dp->payload.get(), dq ? dq->payload.get() : nullptr, false);
                    else {
                        build(mp, dq ? mp + entries : nullptr, true);
                        for (auto [m, d] : {std::pair{mp, dp.get()}, std::pair{mp + entries, dq.get()}})
                            if (d && sides->monomial_left)
                                cuda_gl::launch_complex_products(m, n * n, sides->dense.get(), 0, d->payload.get(),
                                                                 uint32_t(blocks));
                            else if (d)
                                cuda_gl::launch_complex_products(sides->dense.get(), 0, m, n * n, d->payload.get(),
                                                                 uint32_t(blocks));
                    }
                    p.emplace_back(std::move(dp), input, output);
                    if (dq) q.emplace_back(std::move(dq), input, output);
                }
}

void gl_stage(GLContext&, GLColumnTable& table, bool release) {
    if (release) static_cast<GLBackend::ColumnState*>(table.state.get())->device.reset();
}

void gl_stream_in(GLContext& ctx, GLColumnTable& next, GLColumnTable& previous) {
    auto& to = *static_cast<GLBackend::ColumnState*>(next.state.get());
    auto& from = *static_cast<GLBackend::ColumnState*>(previous.state.get());
    if (!from.device || to.bytes != from.bytes) fail("gl_stream_in: previous must be resident, of the same size");
    ctx.impl().build_columns(to, from.device->get());
    to.device = std::move(from.device);
    from.device.reset();
}

void gl_prefetch(GLContext& ctx, GLColumnTable& table) {
    ctx.impl().prefetch_matrix(static_cast<GLBackend::ColumnState*>(table.state.get())->source.matrix.get());
}

GLSliceCiphertext gl_columns_dot(GLContext& ctx, const GLColumnTable& table, size_t first,
                                 std::span<const GLSliceCiphertext* const> slices) {
    if (!table.state || slices.empty() || first + slices.size() > table.plaintexts)
        fail("gl_columns_dot: plaintexts out of range");
    for (const GLSliceCiphertext* s : slices)
        if (s->level() != slices[0]->level()) fail("gl_columns_dot: the slices are at one level");
    require_droppable(*slices[0], "gl_columns_dot");
    require_table_scale(ctx, *slices[0], "gl_columns_dot");
    GLBackend& b = ctx.impl();
    const auto& s = *static_cast<const GLBackend::ColumnState*>(table.state.get());
    if (!s.device) fail("gl_columns_dot: the table is staged");
    std::vector<const GLDeviceCiphertext*> srcs;
    for (const GLSliceCiphertext* slice : slices) srcs.push_back(&device(*slice));
    const size_t physical = srcs[0]->level, l = b.schedule_.logical(physical);
    const size_t columns = table.columns, stride = b.ctx_.n() * columns * sizeof(std::complex<float>);
    const cuda_gl::GLColumnSlab slab = cuda_gl::gl_device_encode_columns(
        b.ctx_, static_cast<const char*>(s.device->get()) + first * stride, b.column_tx_->get(),
        b.column_transform(columns), srcs.size(), columns, physical, b.table(l));
    return b.wrap_slice(cuda_gl::gl_device_columns_dot(b.ctx_, srcs, slab, b.table_.step(l)));
}

namespace {

enum class GLBroadcastOp { Add, Sub, Mul };

void broadcast(GLContext& ctx, GLCiphertext& ct, const GLSliceCiphertext& slice, GLBroadcastOp op, const char* who) {
    require_compatible(ctx, ct, slice, who);
    require_xw(ct, who);
    std::optional<GLSliceCiphertext> scratch;
    const GLSliceCiphertext& aligned = align_levels(ctx, ct, slice, scratch);
    if (op == GLBroadcastOp::Mul) require_droppable(ct, who);
    GLBackend& b = ctx.impl();
    GLDeviceCiphertext& c = device(ct);
    const GLDeviceCiphertext& s = device(aligned);
    b.to_domain(c, GLDomain::EvalXW);
    b.same_label(c, s);
    if (op == GLBroadcastOp::Mul) b.plane_product(c, s);
    else cuda_gl::gl_device_affine_broadcast_k1_eval_xw_inplace(b.ctx_, c, true, s, op == GLBroadcastOp::Add ? 1 : -1);
}

}  // namespace

void gl_add_inplace(GLContext& ctx, GLCiphertext& ct, const GLSliceCiphertext& slice) {
    broadcast(ctx, ct, slice, GLBroadcastOp::Add, "gl_add_inplace");
}

void gl_sub_inplace(GLContext& ctx, GLCiphertext& ct, const GLSliceCiphertext& slice) {
    broadcast(ctx, ct, slice, GLBroadcastOp::Sub, "gl_sub_inplace");
}

void gl_mul_inplace(GLContext& ctx, GLCiphertext& ct, const GLSliceCiphertext& slice) {
    broadcast(ctx, ct, slice, GLBroadcastOp::Mul, "gl_mul_inplace");
}
