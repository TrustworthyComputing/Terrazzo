#include "front/gl_cuda_backend.hpp"
#include "gl/context/gl_key_seed.hpp"
#include "gl/encoding/gl_encoding.hpp"
#include "math/fft.hpp"
#include "math/ntt.hpp"
#include "operations/arith/gl_device_matmul_kernels.hpp"
#include "operations/arith/gl_device_sanitize_kernel.hpp"
#include "operations/arith/gl_device_transform_internal.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_plane_ops.hpp"

#include <algorithm>
#include <bit>
#include <numeric>

void gl_y_dft_forward_inplace(const GLHostContext& context, MyVector<Complex>& line, MyVector<Complex>& slots) {
    const auto& plan = context.gl_fft_plan;
    const auto& perm = context.perm_5powers_to_linear;
    const size_t n = plan.length;
    if (line.size() != n || perm.size() != n)
        throw std::invalid_argument("gl_y_dft_forward_inplace: invalid Y line shape");
    slots.resize(n);
    fft_dit(line, plan.twiddle_fft, n);
    bit_reverse_permute_inplace(line, plan.bit_reverse);
    for (size_t k = 0; k < n; ++k) slots[k] = line[perm[k]];
    std::copy(slots.begin(), slots.end(), line.begin());
}

namespace {

// F maps the xw reading M of a ring element to its xyw reading M F.
Matrix gl_y_dft_matrix(const GLHostContext& context) {
    const size_t n = context.gl_fft_plan.length;
    Matrix matrix(n, MyVector<Complex>(n, Complex{}));
    MyVector<Complex> slots(n);
    for (size_t y = 0; y < n; ++y) {
        matrix[y][y] = Complex(1.0, 0.0);
        gl_y_dft_forward_inplace(context, matrix[y], slots);
    }
    return matrix;
}

// The permuted, twisted Fourier matrix is unitary up to its factor n.
Matrix gl_y_inverse_dft_matrix(const Matrix& forward) {
    const size_t n = forward.size();
    Matrix inverse(n, MyVector<Complex>(n));
    for (size_t row = 0; row < n; ++row)
        for (size_t column = 0; column < n; ++column)
            inverse[row][column] = std::conj(forward[column][row]) / static_cast<double>(n);
    return inverse;
}

MyVector<Complex> per_w_payload(const GLHostContext& cpu, const MyVector<Matrix>& operand, bool coefficient_basis) {
    const std::size_t n = cpu.params.getN(), phi = cpu.params.getPhi();
    MyVector<Complex> payload(phi * n * n);
    // Clear coefficients are [(x * n + y) * phi + w].
    const auto store = [&](const MyVector<Complex>& v, auto&& entry) {
        for (std::size_t k = 0; k < n; ++k)
            for (std::size_t c = 0; c < n; ++c)
                for (std::size_t w = 0; w < phi; ++w) payload[(k * phi + w) * n + c] = entry(v, k, c, w);
    };
    if (coefficient_basis) {
        store(gl_encode_clear_coefficients(cpu, operand, {false, false, true}),
              [&](const MyVector<Complex>& v, std::size_t k, std::size_t c, std::size_t w) {
                  return v[(k * n + c) * phi + w];
              });
        return payload;
    }
    const GLRaderFFTPlan& plan = cpu.gl_rader_fft_plan;
    MyVector<std::size_t> slot_of(plan.p, 0);
    for (std::size_t l = 0; l < phi; ++l) slot_of[plan.generator_powers[l]] = l;
    MyVector<Matrix> slots(phi);
    for (std::size_t l = 0; l < phi; ++l) slots[l] = operand[slot_of[(plan.p - plan.generator_powers[l]) % plan.p]];
    store(gl_encode_matmul_clear_coefficients(cpu, slots),
          [&](const MyVector<Complex>& v, std::size_t k, std::size_t c, std::size_t w) {
              const Complex z = std::conj(v[(((n - c) % n) * n + k) * phi + w]);
              return c == 0 ? z : Complex(z.imag(), -z.real());
          });
    return payload;
}

// An xw message M reads M F in xyw, so the operand folds to F^-1 A (xw input) or A F (xw output).
MyVector<Matrix> fold_pcmm_layouts(const GLHostContext& host, std::span<const Matrix> operand,
                                   GLMessageEncodingState input, GLMessageEncodingState output) {
    if (operand.empty()) fail("PCMM: the operand is empty");
    const bool from_xw = input == GLMessageEncodingState::xw(), to_xw = output == GLMessageEncodingState::xw();
    const bool constant =
        std::all_of(operand.begin(), operand.end(), [&](const Matrix& m) { return m == operand.front(); });
    MyVector<Matrix> folded(constant ? operand.begin() + operand.size() - 1 : operand.begin(), operand.end());
    if (from_xw || to_xw) {
        const size_t n = host.gl_fft_plan.length;
        MyVector<Complex> line(n), slots(n);
        const auto to_slots = [&](MyVector<Complex>& v) {
            gl_y_dft_forward_inplace(host, v, slots);
        };
        for (Matrix& a : folded) {
            if (from_xw)
                for (size_t c = 0; c < n; ++c) {
                    for (size_t r = 0; r < n; ++r) line[r] = std::conj(a[r][c]);
                    to_slots(line);
                    for (size_t r = 0; r < n; ++r) a[r][c] = std::conj(line[r]) / static_cast<double>(n);
                }
            if (to_xw)
                for (auto& row : a) to_slots(row);
        }
    }
    if (constant) folded.resize(operand.size(), folded.front());
    return folded;
}

}  // namespace

GLLevelSchedule schedule_of(const GLParamsConfig& desc) {
    GLLevelSchedule schedule;
    for (size_t l = desc.bootstrap_mult_levels ? cuda_gl::kGlBts16ApplicationFloorLogicalLevel : 0; l < desc.level_q_counts.size(); ++l)
        schedule.levels.push_back({desc.level_q_counts[l], desc.level_sprout_bits[l]});
    return schedule;
}

double gl_fp16(double x) {
    if (!(std::abs(x) <= 65504.0)) fail("gl_fp16: the value is outside binary16's range");
    if (x == 0.0) return x;
    int e = 0;
    (void)std::frexp(x, &e);
    const int quantum = std::max(e - 11, -24);  // 11 significant bits; subnormal step 2^-24
    return std::ldexp(std::nearbyint(std::ldexp(x, -quantum)), quantum);
}

GLBackend::GLBackend(const GLParamsConfig& params)
    : ctx_(params), schedule_(schedule_of(ctx_.desc())) {
    build_scale_table();
    build_y_rotations();
    const Matrix y_dft = gl_y_dft_matrix(ctx_.host()), y_dft_inverse = gl_y_inverse_dft_matrix(y_dft);
    for (const bool inverse : {false, true}) {
        y_dft_matrix_[inverse].payload =
            upload(interleaved(gl_encode_matmul_clear_coefficients(ctx_.host(),
                                                                   std::span(inverse ? &y_dft_inverse : &y_dft, 1))));
        y_dft_matrix_[inverse].fp64 = true;
    }
    // Y plane 0 of a zero encryption (b = e - a s) for sanitization.
    if (ctx_.desc().public_key) {
        const size_t level = std::min(ctx_.max_level(), cuda_gl::kGlSanitizeMaxLimbs - 1);
        const MyVector<Matrix> zero(ctx_.phi(), Matrix(ctx_.n(), MyVector<Complex>(ctx_.n())));
        public_key_ = cuda_gl::gl_device_copy_y_tile(
            ctx_, ctx_.encrypt_u32(zero, level, GLMessageEncodingState::xw(), 0, 0, schedule_.at(0).scale), 0,
            false);
        const GLKeySeed seed = gl_draw_key_seed();
        std::copy(seed.w, seed.w + 8, flood_seed_);
    }
}

GLDeviceCiphertext GLBackend::restore(const GLCiphertextStorage& off, std::shared_ptr<CUevent_st>* ready) {
    GLDeviceCiphertext d;
    static_cast<cuda_gl::GLCiphertextMetadata&>(d) = off.ct;
    d.comps.resize(off.ct.comps.size());
    if (ready) after_compute(copy_stream());
    size_t i = 0, offset = 0;
    for (auto& p : d.comps)
        if (const auto [limbs, y] = off.shapes.at(i++); limbs)
            p = std::make_unique<cuda_gl::GLDevicePoly3D>(ctx_.n(), ctx_.phi(), limbs, y);
    stored_planes(d, [&](int32_t* plane, size_t bytes) {
        copy(plane, static_cast<char*>(off.offloaded.get()) + offset, bytes, cudaMemcpyHostToDevice, ready != nullptr);
        offset += bytes;
    });
    if (ready) GL_CUDA_CHECK(cudaEventRecord((*ready = event()).get(), copy_stream()));
    return d;
}

void GLBackend::copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, bool async) {
    if (async) GL_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, copy_stream()));
    else GL_CUDA_CHECK(cudaMemcpy(dst, src, bytes, kind));
}

std::shared_ptr<CUevent_st> GLBackend::event() {
    cudaEvent_t e = nullptr;
    GL_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    return std::shared_ptr<CUevent_st>(e, [](cudaEvent_t x) { (void)cudaEventDestroy(x); });
}

cudaStream_t GLBackend::copy_stream() {
    if (!copy_stream_) {
        cudaStream_t stream = nullptr;
        GL_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        copy_stream_.reset(stream, [](cudaStream_t x) { (void)cudaStreamDestroy(x); });
    }
    return copy_stream_.get();
}

void GLBackend::after_compute(cudaStream_t stream) {
    const auto e = event();
    GL_CUDA_CHECK(cudaEventRecord(e.get(), cudaStreamPerThread));
    GL_CUDA_CHECK(cudaStreamWaitEvent(stream, e.get()));
}

void GLBackend::sweep() {
    std::erase_if(storing_, [](const auto& s) { return cudaEventQuery(s.first.get()) == cudaSuccess; });
}

GLCiphertext GLBackend::clone(const GLCiphertext& ct) {
    if (const GLCiphertextStorage& off = ct.storage(); off.offloaded) {
        if (!off.pending) return wrap(restore(off));
        GL_CUDA_CHECK(cudaStreamWaitEvent(cudaStreamPerThread, off.ready.get()));
        GLDeviceCiphertext d = std::move(*off.pending);
        off.pending.reset();
        return wrap(std::move(d));
    }
    return wrap(cuda_gl::gl_device_clone(ctx_, device(ct)));
}

void GLBackend::add_inplace(GLCiphertext& lhs, const GLCiphertext& rhs, bool subtract) {
    to_domain(device(lhs), device(rhs).domain);
    same_label(device(lhs), device(rhs));
    cuda_gl::gl_device_add_inplace(ctx_, device(lhs), device(rhs), subtract);
}

void GLBackend::mul_inplace(GLCiphertext& lhs, GLCiphertext& rhs, bool consume) {
    GLDeviceCiphertext& l = device(lhs);
    GLDeviceCiphertext& r = device(rhs);
    if (is_xw(l)) {
        to_domain(r, GLDomain::EvalXW);
        plane_product(l, r);
        if (consume && &l != &r) r = {};
        return;
    }
    to_domain(l, GLDomain::EvalXYW);
    to_domain(r, GLDomain::EvalXYW);
    cuda_gl::gl_device_mult_inplace(ctx_, l, r);
    to_domain(l, GLDomain::EvalXW);
    relinearize(l);
}

void GLBackend::relinearize(GLDeviceCiphertext& c) {
    const auto step = table_.step(schedule_.logical(c.level));
    cuda_gl::gl_device_relin_inplace(ctx_, c, &step);
}

void GLBackend::mul_const(GLDeviceCiphertext& c, double constant) {
    const size_t l = schedule_.logical(c.level);
    const long double magnitude = std::abs(static_cast<long double>(constant)) * table(l);
    if (!(magnitude < 0x1p62L / static_cast<long double>(table_.prescales[l])))
        fail("the constant times the scale exceeds the prescale range");
    const uint64_t k = static_cast<uint64_t>(std::llroundl(magnitude));
    if (k == 0) {
        to_domain(c, GLDomain::EvalXW);
        cuda_gl::gl_device_zero_planes(cuda_gl::ciphertext_planes(c, c.limb_count(), c.sprout_limb_count), c.comps[0]->plane_elems());
        rescale_down(c);
    } else {
        rescale_down(c, k);
    }
    c.relabel(table(l - 1));
    if (constant < 0.0) negate(c);
}

void GLBackend::modswitch(GLDeviceCiphertext& c, size_t level) {
    to_domain(c, GLDomain::EvalXW);
    for (size_t j = level + 1; j < schedule_.logical(c.level); ++j)
        if (step_factor(c, j, std::min(c.sprout_bits, schedule_.at(j).sprout_bits)) >= 0x1p31L) {
            drop_to(c, j);
            break;
        }
    for (size_t l = schedule_.logical(c.level); l > level; --l) {
        const GLLogicalLevel& out = schedule_.at(l - 1);
        const long double factor = step_factor(c, l, c.sprout_bits);
        if (!(factor >= 1.0L) || factor > 0x1p62L)
            fail("modulus switch: no integer factor lands on the table (logical " + std::to_string(l) +
                 ", in 2^" + std::to_string(double(std::log2(c.scale))) + ", out 2^" +
                 std::to_string(double(std::log2(out.scale))) + ", divisor 2^" +
                 std::to_string(double(std::log2(table_.divisors[l]))) + ", prescale " +
                 std::to_string(table_.prescales[l]) +
                 ", factor 2^" + std::to_string(double(std::log2(factor))) + ")");
        cuda_gl::gl_device_rescale_inplace(ctx_, c, {out.q_count - 1, out.sprout_bits},
                                           static_cast<uint64_t>(std::llroundl(factor)));
        c.relabel(out.scale);
    }
}

GLIfftOperand GLBackend::ifft_encode(std::span<const Matrix> operand, GLMessageEncodingState input,
                                     GLMessageEncodingState output) {
    const bool coefficient_basis = input == GLMessageEncodingState::xw() && output == GLMessageEncodingState::xw();
    if (operand.size() != 1) {
        auto device = std::make_unique<GLDeviceIfftOperand>();
        store(*device, interleaved(per_w_payload(
            ctx_.host(),
            coefficient_basis ? MyVector<Matrix>(operand.begin(), operand.end())
                              : fold_pcmm_layouts(ctx_.host(), operand, input, output),
            coefficient_basis)), /*fp64=*/true);
        device->coefficient_basis = coefficient_basis;
        device->per_w = true;
        return GLIfftOperand(std::move(device), input, output);
    }
    if (auto device = factored(operand.front(), input, output, coefficient_basis))
        return GLIfftOperand(std::move(device), input, output);
    const size_t n = ctx_.n();
    MyVector<Complex> values(n * n);
    if (coefficient_basis) {
        for (size_t k = 0; k < n; ++k)
            for (size_t j = 0; j < n; ++j) values[k * n + j] = operand.front()[k][j];
    } else {
        const Matrix folded = fold_pcmm_layouts(ctx_.host(), operand, input, output)[0];
        values = gl_encode_matmul_clear_coefficients(ctx_.host(), std::span(&folded, 1));
    }
    auto device = std::make_unique<GLDeviceIfftOperand>();
    store(*device, interleaved(values), false);
    device->coefficient_basis = coefficient_basis;
    return GLIfftOperand(std::move(device), input, output);
}

std::unique_ptr<GLDeviceIfftOperand> GLBackend::factored(const Matrix& a, GLMessageEncodingState input,
                                                         GLMessageEncodingState output, bool coefficient_basis) {
    const size_t n = ctx_.n();
    const auto b = [&](size_t r, size_t c) { return coefficient_basis ? a[r][c] : std::conj(a[c][r]); };
    size_t rows = 0, cols = 0;
    for (size_t r = 0; r < n; ++r)
        for (size_t c = 0; c < n; ++c)
            if (b(r, c) != Complex(0.0)) rows = std::max(rows, r + 1), cols = std::max(cols, c + 1);
    const bool by_rows = rows <= cols;
    const size_t m = std::max<size_t>(1, by_rows ? rows : cols);
    if (m > n / 2) return nullptr;
    const auto layout = std::make_pair(input == GLMessageEncodingState::xw(), output == GLMessageEncodingState::xw());
    const auto& factors = tensor_factors(layout, coefficient_basis, input, output);
    const std::vector<Complex>& l = factors.first;  // no structured binding: OpenMP regions read it
    const std::vector<Complex>& r = factors.second;
    const size_t height = by_rows ? m : n, width = by_rows ? n : m;
    std::vector<double> own(2 * m * n);
#pragma omp parallel for
    for (size_t x = 0; x < height; ++x)
        for (size_t y = 0; y < width; ++y) {
            Complex sum = 0.0;
            for (size_t t = 0; t < n; ++t) sum += by_rows ? b(x, t) * r[t * n + y] : l[x * n + t] * b(t, y);
            own[2 * (x * width + y)] = sum.real();
            own[2 * (x * width + y) + 1] = sum.imag();
        }
    auto& shared = factor_cache_[std::make_tuple(layout.first, layout.second, by_rows, m)];
    if (!shared) {
        std::vector<float> slice(2 * m * n);
        for (size_t i = 0; i < m * n; ++i) {
            const Complex v = by_rows ? l[(i / m) * n + i % m] : r[i];
            slice[2 * i] = static_cast<float>(v.real());
            slice[2 * i + 1] = static_cast<float>(v.imag());
        }
        shared = upload(slice);
    }
    auto device = std::make_unique<GLDeviceIfftOperand>();
    store(*device, std::move(own), false);
    device->coefficient_basis = coefficient_basis;
    device->rank = static_cast<uint32_t>(m);
    device->left_shared = by_rows;
    device->factor = shared;
    return device;
}

MyVector<Complex> GLBackend::dense_payload(const Matrix& a, GLMessageEncodingState input, GLMessageEncodingState output) {
    const Matrix folded = fold_pcmm_layouts(ctx_.host(), std::span(&a, 1), input, output)[0];
    return gl_encode_matmul_clear_coefficients(ctx_.host(), std::span(&folded, 1));
}

GLBackend::Sides GLBackend::bilinear_sides(const std::function<MyVector<Complex>(const Matrix&)>& image) const {
    const size_t n = ctx_.n();
    const auto unit = [&](size_t r, size_t c) {
        Matrix e(n, MyVector<Complex>(n));
        e[r][c] = 1.0;
        return image(e);
    };
    const MyVector<Complex> t00 = unit(0, 0);
    size_t pivot = 0;
    for (size_t i = 1; i < t00.size(); ++i)
        if (std::abs(t00[i]) > std::abs(t00[pivot])) pivot = i;
    std::vector<Complex> a(n * n), b(n * n);
#pragma omp parallel for
    for (size_t i = 0; i < n; ++i) {
        const MyVector<Complex> column = unit(i, 0), row = unit(0, i);
        for (size_t r = 0; r < n; ++r) {
            a[r * n + i] = column[r * n + pivot % n];
            b[i * n + r] = row[pivot / n * n + r] / t00[pivot];
        }
    }
    Matrix e(n, MyVector<Complex>(n));
    for (size_t r = 0; r < n; ++r)
        for (size_t c = 0; c < n; ++c) e[r][c] = Complex(std::cos(double(3 * r + 7 * c)), std::sin(double(5 * r + c)));
    const MyVector<Complex> want = image(e);
    double error = 0.0, size = 0.0;
    std::vector<Complex> am(n * n);
    for (size_t r = 0; r < n; ++r)
        for (size_t k = 0; k < n; ++k)
            for (size_t c = 0; c < n; ++c) am[r * n + c] += a[r * n + k] * e[k][c];
    for (size_t r = 0; r < n; ++r)
        for (size_t c = 0; c < n; ++c) {
            Complex got = 0.0;
            for (size_t k = 0; k < n; ++k) got += am[r * n + k] * b[k * n + c];
            error = std::max(error, std::abs(got - want[r * n + c])), size = std::max(size, std::abs(want[r * n + c]));
        }
    if (error > 1e-9 * size) fail("the PCMM payload is not a product of the matrix on both sides");
    return {std::move(a), std::move(b)};
}

// The dense payload of an operand a is L conj(a^T) R.
GLBackend::Sides& GLBackend::tensor_factors(std::pair<bool, bool> layout, bool coefficient_basis,
                                           GLMessageEncodingState input, GLMessageEncodingState output) {
    auto& f = tensor_factors_[layout];
    if (!f.first.empty()) return f;
    const size_t n = ctx_.n();
    if (!coefficient_basis)
        return f = bilinear_sides([&](const Matrix& m) {
            Matrix t(n, MyVector<Complex>(n));
            for (size_t r = 0; r < n; ++r)
                for (size_t c = 0; c < n; ++c) t[c][r] = std::conj(m[r][c]);
            return dense_payload(t, input, output);
        });
    f.first.assign(n * n, Complex(0.0));
    f.second.assign(n * n, Complex(0.0));
    for (size_t i = 0; i < n; ++i) f.first[i * n + i] = f.second[i * n + i] = 1.0;
    return f;
}

std::shared_ptr<void> GLBackend::pin(size_t bytes) {
    bytes = (bytes + 255) / 256 * 256;
    if (!stage_chunk_ || stage_used_ + bytes > stage_size_) {
        stage_size_ = std::max<size_t>(bytes, size_t{256} << 20);
        stage_chunk_ = cuda_gl::gl_device_pinned_host(stage_size_);
        stage_used_ = 0;
    }
    stage_used_ += bytes;
    return std::shared_ptr<void>(stage_chunk_, static_cast<char*>(stage_chunk_.get()) + stage_used_ - bytes);
}

MyVector<Complex> GLBackend::payload_tile(const Matrix& folded, bool coefficient_basis) {
    const size_t n = ctx_.n();
    MyVector<Complex> tile(n * n);
    const MyVector<Complex> v =
        coefficient_basis ? MyVector<Complex>{} : gl_encode_matmul_clear_coefficients(ctx_.host(), std::span(&folded, 1));
    for (size_t k = 0; k < n; ++k)
        for (size_t c = 0; c < n; ++c) {
            if (coefficient_basis) {
                tile[k * n + c] = folded[k][c];
                continue;
            }
            const Complex z = std::conj(v[((n - c) % n) * n + k]);
            tile[k * n + c] = c == 0 ? z : Complex(z.imag(), -z.real());
        }
    return tile;
}

std::shared_ptr<void> GLBackend::block_selectors(std::span<const uint16_t> slot_block, size_t blocks, bool coefficient_basis) {
    auto key = std::make_pair(std::vector<uint16_t>(slot_block.begin(), slot_block.end()), coefficient_basis);
    if (const auto it = selector_cache_.find(key); it != selector_cache_.end()) return it->second;
    const size_t n = ctx_.n(), phi = ctx_.phi();
    Matrix m0(n, MyVector<Complex>(n));
    for (size_t k = 0; k < n; ++k)
        for (size_t c = 0; c < n; ++c) m0[k][c] = Complex(std::cos(double(3 * k + 7 * c)), std::sin(double(5 * k + c)));
    const MyVector<Complex> tile = payload_tile(m0, coefficient_basis);
    size_t probe = 0;
    for (size_t e = 1; e < tile.size(); ++e)
        if (std::abs(tile[e]) > std::abs(tile[probe])) probe = e;
    std::vector<float> selectors(2 * blocks * phi);
    bool separable = true;
#pragma omp parallel for reduction(&& : separable)
    for (size_t b = 0; b < blocks; ++b) {
        MyVector<Matrix> operand(phi, Matrix(n, MyVector<Complex>(n)));
        for (size_t w = 0; w < phi; ++w)
            if (slot_block[w] == b) operand[w] = m0;
        const MyVector<Complex> payload = per_w_payload(ctx_.host(), operand, coefficient_basis);
        double scale = 0.0, residual = 0.0;
        for (size_t w = 0; w < phi; ++w) {
            const Complex s = payload[(probe / n * phi + w) * n + probe % n] / tile[probe];
            selectors[2 * (b * phi + w)] = static_cast<float>(s.real());
            selectors[2 * (b * phi + w) + 1] = static_cast<float>(s.imag());
            for (size_t e = 0; e < n * n; ++e) {
                const Complex expected = payload[(e / n * phi + w) * n + e % n];
                scale = std::max(scale, std::abs(expected));
                residual = std::max(residual, std::abs(expected - s * tile[e]));
            }
        }
        separable = separable && residual <= 1e-9 * scale;
    }
    if (!separable) fail("block operand payload is not separable");
    return selector_cache_[std::move(key)] = upload(selectors);
}

cuda_gl::GLIfftOperandView GLBackend::device_ifft_operand(const GLDeviceIfftOperand& op, long double scale,
                                                          double magnitude, cuda_gl::GLDeviceBuffer* expanded) const {
    if (!op.payload) fail("the operand is staged on the host: gl_stream_in it first");
    const void* packed = op.payload.get();
    if (op.rank) {
        if (!expanded) fail("a factored operand needs an expansion buffer");
        const size_t n = ctx_.n();
        *expanded = cuda_gl::gl_device_make_buffer(2 * n * n * sizeof(float), nullptr);
        const auto* own = static_cast<const float*>(op.payload.get());
        const auto* shared = static_cast<const float*>(op.factor.get());
        cuda_gl::launch_factored_operand(op.left_shared ? shared : own, op.left_shared ? own : shared,
                                         static_cast<float*>(expanded->get()), static_cast<uint32_t>(n), op.rank);
        packed = expanded->get();
    }
    return {packed, ctx_.n(), 1.0 / magnitude, !op.fp64, op.coefficient_basis, static_cast<double>(scale) * magnitude,
            op.per_w, op.selectors.get(), op.blocks};
}

void GLBackend::y_dft_inplace(GLCiphertext& ct, bool cts) {
    GLDeviceCiphertext& c = device(ct);
    const long double scale = table(schedule_.logical(c.level));
    to_domain(c, GLDomain::EvalXW);
    c.set_state(GLDomain::EvalXW, GLMessageEncodingState::xyw());
    cuda_gl::gl_device_matmul(ctx_, c, c, device_ifft_operand(y_dft_matrix_[cts], scale, 1.0));
    rescale_down(c);
    c.set_state(c.domain, cts ? GLMessageEncodingState::xyw() : GLMessageEncodingState::xw());
}

void GLBackend::eval_poly(GLDeviceCiphertext& c, const std::vector<double>& coeffs, bool parts,
                          GLDeviceCiphertext* conjugate) {
    const size_t in = schedule_.logical(c.level);
    const size_t out = in - static_cast<size_t>(std::bit_width(coeffs.size() - 1));
    const auto plan = rescale_plan(in, out);
    const long double input_scale = c.scale;
    const long double ratio = table(out) / input_scale;
    std::vector<double> scaled(coeffs);
    for (double& v : scaled) v = static_cast<double>(v * ratio);
    to_domain(c, GLDomain::EvalXW);
    if (!parts) cuda_gl::gl_device_canonicalize_sprout_eval_xw_inplace(ctx_, c);
    c.logical_scale = input_scale;
    cuda_gl::gl_device_eval_cheb_xw_inplace(ctx_, c, scaled, plan, parts, conjugate);
    if (schedule_.logical(c.level) != out || std::abs(c.scale / input_scale - 1.0L) > 1e-12L)
        fail("polynomial landed off its expected level or scale");
    c.relabel(table(out));
}

void GLBackend::mul_integer(GLDeviceCiphertext& c, uint64_t k) {
    cuda_gl::gl_device_multiply_integer_scalar_eval_xw_inplace(ctx_, c, k, c.scale);
}

GLSliceCiphertext GLBackend::sum_columns(const GLCiphertext& ct) {
    GLDeviceCiphertext& source = const_cast<GLDeviceCiphertext&>(device(ct));  // domain move only
    to_domain(source, GLDomain::EvalXW);
    return wrap_slice(cuda_gl::gl_device_row_sum_eval_xw(ctx_, source));
}

GLSliceCiphertext GLBackend::clone(const GLSliceCiphertext& slice) {
    return wrap_slice(cuda_gl::gl_device_clone(ctx_, device(slice)));
}

void GLBackend::add_inplace(GLSliceCiphertext& lhs, const GLSliceCiphertext& rhs, bool subtract) {
    same_label(device(lhs), device(rhs));
    cuda_gl::gl_device_add_inplace(ctx_, device(lhs), device(rhs), subtract);
}

const void* GLBackend::column_transform(size_t columns) {
    const size_t n = ctx_.n(), phi = ctx_.phi();
    if (!column_tx_) {
        const auto& fft = ctx_.host().gl_fft_plan;
        const auto& perm = ctx_.host().perm_5powers_to_linear;
        const Matrix tx = gl_linear_map_matrix(n, [&](MyVector<Complex>& line) {
            bit_reverse_permute_inplace(line, fft.bit_reverse);
            ifft_dif(line, fft.twiddle_ifft, fft.length, 1.0);
        });
        std::vector<float> txp(2 * n * n);
        for (size_t r = 0; r < n; ++r)
            for (size_t x = 0; x < n; ++x)
                txp[2 * (x * n + r)] = float(tx[r][perm[x]].real()), txp[2 * (x * n + r) + 1] = float(tx[r][perm[x]].imag());
        column_tx_ = cuda_gl::gl_device_upload_persistent(txp.data(), txp.size() * sizeof(float));
    }
    auto& mwt = column_mw_[columns];
    if (!mwt) {
        const auto& rader = ctx_.host().gl_rader_fft_plan;
        const Matrix tw = gl_linear_map_matrix(phi, [&](MyVector<Complex>& line) { rader_fft_line(line.data(), rader, true); });
        std::vector<float> m(2 * columns * phi, 0.0f);
        for (size_t c = 0; c < phi; ++c)
            for (size_t w = 0; w < phi; ++w) {
                float* const v = &m[2 * (c * columns + w / (phi / columns))];
                v[0] += float(tw[c][w].real()), v[1] += float(tw[c][w].imag());
            }
        mwt = cuda_gl::gl_device_upload_persistent(m.data(), m.size() * sizeof(float));
    }
    return mwt->get();
}

void GLBackend::prefetch_matrix(const void* state) {
    const auto& m = *static_cast<const MatrixState*>(state);
    if (m.raw) return;
    m.raw = cuda_gl::gl_device_make_buffer(m.bytes(), cudaStreamPerThread);
    after_compute(copy_stream());
    copy(m.raw.get(), m.host.get(), m.bytes(), cudaMemcpyHostToDevice, true);
    GL_CUDA_CHECK(cudaEventRecord((m.ready = event()).get(), copy_stream()));
}

cuda_gl::GLDeviceBuffer GLBackend::fold(const MatrixState& m) {
    const cudaStream_t stream = cudaStreamPerThread;
    cuda_gl::GLDeviceBuffer raw = std::move(m.raw);
    if (raw) {
        GL_CUDA_CHECK(cudaStreamWaitEvent(stream, m.ready.get()));
        m.ready.reset();
    } else {
        raw = cuda_gl::gl_device_make_buffer(m.bytes(), stream);
        GL_CUDA_CHECK(cudaMemcpyAsync(raw.get(), m.host.get(), m.bytes(), cudaMemcpyHostToDevice, stream));
    }
    auto out = cuda_gl::gl_device_make_buffer(m.rows * m.cols * sizeof(float), stream);
    const bool rotate[2] = {m.scale[0] || m.signs[0], m.scale[1] || m.signs[1]};
    bool half = true;
    for (const size_t axis : {1, 0})
        if (rotate[axis] || (axis && !rotate[0])) {
            cuda_gl::launch_rotate_axis(half ? raw.get() : out.get(), half, static_cast<float*>(out.get()),
                                        uint32_t(m.rows), uint32_t(m.cols), axis == 0, uint32_t(m.width[axis]),
                                        static_cast<const float*>(m.scale[axis].get()),
                                        static_cast<const float*>(m.signs[axis].get()),
                                        float(1.0 / std::sqrt(double(m.width[axis]))));
            half = false;
        }
    return out;
}

GLBackend::ViewState GLBackend::view(const GLMatrixView& w) {
    ViewState v{.matrix = std::static_pointer_cast<const MatrixState>(w.matrix.state),
                .transposed = w.transposed,
                .scale = w.scale};
    const auto gather = [&](const std::vector<int32_t>& map, size_t size, uint32_t& count) {
        std::vector<int32_t> g = map;
        if (g.empty()) g.resize(size), std::iota(g.begin(), g.end(), 0);
        if (std::any_of(g.begin(), g.end(), [&](int32_t i) { return i >= int64_t(size); }))
            fail("a matrix view's index is past its matrix");
        count = uint32_t(g.size());
        auto& cached = gather_cache_[g];
        if (!cached) cached = upload(g);
        return cached;
    };
    const size_t rows = v.matrix->rows, cols = v.matrix->cols;
    v.in = gather(w.in, w.transposed ? cols : rows, v.in_count);
    v.out = gather(w.out, w.transposed ? rows : cols, v.out_count);
    return v;
}

void GLBackend::build_columns(const ColumnState& s, void* u) {
    const cuda_gl::GLDeviceBuffer folded = fold(*s.source.matrix);
    cuda_gl::launch_slice_columns(s.source.on(folded), u, s.columns, s.babies, s.in_slices, s.out_slices,
                                  s.real_inputs);
}

const GLBackend::PcmmSides& GLBackend::pcmm_sides(GLMessageEncodingState input, GLMessageEncodingState output) {
    auto& sides = pcmm_sides_[{input == GLMessageEncodingState::xw(), output == GLMessageEncodingState::xw()}];
    if (sides.dense) return sides;
    const size_t n = ctx_.n();
    const Sides probe = bilinear_sides([&](const Matrix& m) {
        return payload_tile(fold_pcmm_layouts(ctx_.host(), std::span(&m, 1), input, output)[0], false);
    });
    const std::vector<Complex>& a = probe.first;
    const std::vector<Complex>& b = probe.second;
    const auto monomial = [&](const std::vector<Complex>& m, bool rows) -> std::optional<PcmmSides> {
        double top = 0.0;
        for (const Complex& z : m) top = std::max(top, std::abs(z));
        std::vector<int32_t> perm(n);
        std::vector<Complex> factor(n);
        for (size_t i = 0; i < n; ++i) {
            size_t count = 0;
            for (size_t j = 0; j < n; ++j)
                if (const Complex z = rows ? m[i * n + j] : m[j * n + i]; std::abs(z) > 1e-12 * top)
                    perm[i] = int32_t(j), factor[i] = z, ++count;
            if (count != 1) return std::nullopt;
        }
        return PcmmSides{.dense = upload(rows ? b : a), .perm = upload(perm), .factor = upload(factor), .monomial_left = rows};
    };
    std::optional<PcmmSides> found = monomial(a, true);
    if (!found) found = monomial(b, false);
    if (!found) fail("gl_prepare_blocks: an encoded layout needs a monomial side");
    return sides = std::move(*found);
}

GLSliceCiphertext GLBackend::wrap_slice(GLDeviceCiphertext ct) {
    return GLSliceCiphertext(std::make_unique<GLCiphertextStorage>(std::move(ct), &schedule_));
}

GLCiphertext GLBackend::wrap(GLDeviceCiphertext ct) {
    return GLCiphertext(std::make_unique<GLCiphertextStorage>(std::move(ct), &schedule_));
}

cuda_gl::GLRescalePlan GLBackend::rescale_plan(size_t from_level, size_t to_level) const {
    const auto [counts, sprout_bits_list] = level_lists(to_level, from_level + 1);
    return cuda_gl::gl_device_make_mod1_rescale_plan(ctx_.q_moduli(), counts, sprout_bits_list,
                                                     static_cast<size_t>(ctx_.desc().log_scale));
}

void GLBackend::store(GLDeviceIfftOperand& device, std::vector<double> payload, bool fp64) {
    if (fp64) {
        device.payload = upload(payload);
        device.fp64 = true;
    } else {
        device.payload = upload(std::vector<float>(payload.begin(), payload.end()));
    }
    device.bytes = payload.size() * (fp64 ? 8 : 4);
}

std::vector<double> GLBackend::interleaved(const MyVector<Complex>& values) {
    std::vector<double> packed(2 * values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        packed[2 * i] = values[i].real();
        packed[2 * i + 1] = values[i].imag();
    }
    return packed;
}

void GLBackend::build_y_rotations() {
    const size_t n = ctx_.n();
    std::vector<std::pair<uint32_t, const GLNTTPlan*>> tables;
    for (size_t t = 0; t <= ctx_.max_level(); ++t) tables.push_back({uint32_t(t), &ctx_.host().bases.q.plans[t]});
    for (size_t j = 0; j < ctx_.shadow_count(); ++j)
        tables.push_back({uint32_t(ctx_.shadow_table_base() + j), &ctx_.host().bases.sprout.plans[j]});
    const auto& bit_reverse = ctx_.host().gl_fft_plan.bit_reverse;
    for (size_t k = 1; k < n; ++k) {
        const uint64_t g = powmod(5, k, 4 * n);
        YRotation rot;
        std::vector<int32_t> lut, factor, from(n), phase(n);
        for (size_t m = 0; m < n; ++m) {
            from[g * m % n] = static_cast<int32_t>(m);
            phase[g * m % n] = static_cast<int32_t>(g * m / n % 4);
        }
        for (size_t i = 0; i < tables.size(); ++i) {
            const GLNTTPlan& plan = *tables[i].second;
            const uint64_t q = plan.q;
            if (q != ctx_.tables().modulus(tables[i].first)) fail("Y rotation: host plan and table limb differ");
            const auto center = [q](uint64_t v) { return static_cast<int32_t>(v > q / 2 ? int64_t(v) - int64_t(q) : int64_t(v)); };
            for (size_t part = 0; part < 2; ++part) {
                const uint64_t twist = part ? plan.x_minus_twist_root : plan.x_plus_twist_root;
                const uint64_t c = powmod(twist, n, q);
                rot.offset[{true, tables[i].first, part}] = lut.size();
                for (const size_t src : gl_x_eval_dst_to_src_map(plan, g, twist, twist, bit_reverse)) {
                    lut.push_back(static_cast<int32_t>(src));
                    factor.push_back(0);
                }
                rot.offset[{false, tables[i].first, part}] = lut.size();
                for (size_t y = 0; y < n; ++y) {
                    const uint64_t f = powmod(c, phase[y], q);
                    const int kind = f == 1 ? 0 : f == q - 1 ? 1 : 2;
                    lut.push_back(from[y] | kind << 16);
                    factor.push_back(kind == 2 ? center(static_cast<uint64_t>(
                                                     (static_cast<unsigned __int128>(f) << 32) % q)) : 0);
                }
            }
        }
        rot.lut = upload(lut);
        rot.factor = upload(factor);
        y_rotations_.emplace(k, std::move(rot));
    }
}

std::pair<std::vector<size_t>, std::vector<uint8_t>> GLBackend::level_lists(size_t first, size_t end) const {
    std::pair<std::vector<size_t>, std::vector<uint8_t>> lists;
    for (size_t l = first; l < end; ++l) {
        lists.first.push_back(schedule_.at(l).q_count);
        lists.second.push_back(schedule_.at(l).sprout_bits);
    }
    return lists;
}

void GLBackend::build_scale_table() {
    const auto [counts, sprout_bits_list] = level_lists(0, schedule_.levels.size());
    schedule_.application_top = ctx_.desc().bootstrap_mult_levels ? ctx_.desc().bootstrap_mult_levels : schedule_.top();
    table_ = cuda_gl::gl_device_scale_table(ctx_.desc(), ctx_.q_moduli(), counts, sprout_bits_list, 0);
    for (size_t l = 0; l < counts.size(); ++l) schedule_.levels[l].scale = table_.scales[l];
}

void GLBackend::negate(GLDeviceCiphertext& c) {
    GLDeviceCiphertext zero = cuda_gl::gl_device_zero_like(ctx_, c, c.level, c.scale, c.sprout_bits);
    zero.set_state(c.domain, c.message_state);
    cuda_gl::gl_device_add_inplace(ctx_, zero, c, true);
    c = std::move(zero);
}

void GLBackend::prepare_bootstrap(GLDeviceCiphertext& c) {
    if (!ctx_.desc().bootstrap_mult_levels) fail("the context has no bootstrap");
    if (schedule_.logical(c.level) == 0) return;
    to_domain(c, GLDomain::EvalXW);
    drop_to(c, 0);
}

void GLBackend::drop_to(GLDeviceCiphertext& c, size_t level) {
    const GLLogicalLevel& out = schedule_.at(level);
    if (out.sprout_bits < c.sprout_bits) cuda_gl::gl_device_align_sprout_bits_inplace(ctx_, c, out.sprout_bits);
    cuda_gl::gl_device_drop_to_level_inplace(c, out.q_count - 1);
}

long double GLBackend::step_factor(const GLDeviceCiphertext& c, size_t l, unsigned sprout_bits) const {
    return schedule_.at(l - 1).scale * table_.divisors[l] *
           std::ldexp(1.0L, int(sprout_bits) - int(schedule_.at(l).sprout_bits)) *
           static_cast<long double>(table_.prescales[l]) / c.scale;
}

void GLBackend::rescale_down(GLDeviceCiphertext& c, uint64_t extra) {
    if (c.domain == GLDomain::EvalW) to_domain(c, GLDomain::EvalXW);
    cuda_gl::gl_device_rescale_inplace(ctx_, c, table_.step(schedule_.logical(c.level)), extra);
}

void GLBackend::plane_product(GLDeviceCiphertext& l, const GLDeviceCiphertext& r) {
    to_domain(l, GLDomain::EvalXW);
    const size_t level = schedule_.logical(l.level);
    cuda_gl::gl_device_align_sprout_bits_inplace(ctx_, l, schedule_.at(level).sprout_bits);
    cuda_gl::gl_device_product(ctx_, l, l, &l == &r ? l : r, table_.step(level));
    land_on_table(l, level - 1);
}

void GLBackend::land_on_table(GLDeviceCiphertext& c, size_t logical) {
    if (schedule_.logical(c.level) != logical || std::abs(c.scale / table(logical) - 1.0L) > 1e-9L)
        fail("a planned product missed its table level or scale");
    c.relabel(table(logical));
}

void GLBackend::same_label(GLDeviceCiphertext& lhs, const GLDeviceCiphertext& rhs) {
    if (lhs.scale != rhs.scale && std::abs(lhs.scale / rhs.scale - 1.0L) <= 1e-12L) {
        lhs.scale = rhs.scale;
        lhs.exact_scale = rhs.exact_scale;
        lhs.logical_scale = rhs.logical_scale;
    }
}

void GLBackend::to_domain(GLDeviceCiphertext& ct, GLDomain target) {
    if (ct.domain == target) return;
    const auto supported = [](GLDomain d) {
        return d == GLDomain::EvalW || d == GLDomain::EvalXW || d == GLDomain::EvalXYW;
    };
    if (!supported(ct.domain) || !supported(target)) fail("unsupported physical domain move");
    if (ct.domain == GLDomain::EvalXYW) cuda_gl::gl_device_eval_y_inplace(ctx_, ct, true);
    if (ct.domain == GLDomain::EvalW) {
        cuda_gl::gl_device_transform_poly(ctx_, ct, cuda_gl::GLAxis::X, cuda_gl::GLNTTDirection::kForward);
        ct.set_state(GLDomain::EvalXW, ct.message_state);
    }
    if (target == GLDomain::EvalW) {
        cuda_gl::gl_device_transform_poly(ctx_, ct, cuda_gl::GLAxis::X, cuda_gl::GLNTTDirection::kInverse);
        ct.set_state(GLDomain::EvalW, ct.message_state);
    } else if (target == GLDomain::EvalXYW) cuda_gl::gl_device_eval_y_inplace(ctx_, ct, false);
}
