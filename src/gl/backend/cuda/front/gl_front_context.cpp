#include "front/gl_cuda_backend.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include "runtime/cuda_check.cuh"

#include <algorithm>

GLCiphertext::GLCiphertext(std::unique_ptr<GLCiphertextStorage> storage) : storage_(std::move(storage)) {}
GLCiphertext::GLCiphertext(GLCiphertext&&) noexcept = default;
GLCiphertext& GLCiphertext::operator=(GLCiphertext&&) noexcept = default;
GLCiphertext::~GLCiphertext() = default;
size_t GLCiphertext::level() const {
    return storage_->schedule->logical(storage_->fresh ? storage_->fresh->level : storage_->ct.level);
}
long double GLCiphertext::scale() const { return storage_->fresh ? storage_->fresh->scale : storage_->ct.scale; }
GLMessageEncodingState GLCiphertext::state() const {
    return storage_->fresh ? storage_->fresh->message_encoding : storage_->ct.message_state;
}

const GLLogicalLevel& GLLevelSchedule::at(size_t logical) const {
    if (logical >= levels.size()) fail("logical level " + std::to_string(logical) + " is outside the schedule");
    return levels[logical];
}

size_t GLLevelSchedule::logical(size_t physical) const {
    for (size_t l = 0; l < levels.size(); ++l)
        if (levels[l].q_count == physical + 1) return l;
    fail("physical level " + std::to_string(physical) + " ends no logical level");
}

size_t gl_application_top(const GLParamsRequest& request) { return request.mult_depth; }

GLContext::GLContext(const GLParamsRequest& request) : impl_(std::make_unique<GLBackend>(gl_cuda_params(request))) {
    for (const auto& interval : request.requirements.bootstrap_intervals)
        if (!(interval.lo < interval.hi && std::isfinite(interval.hi - interval.lo)))
            fail("a bootstrap interval needs finite lo < hi");
}

GLContext::~GLContext() = default;
GLContext::GLContext(GLContext&&) noexcept = default;
GLContext& GLContext::operator=(GLContext&&) noexcept = default;

const GLParams& GLContext::params() const { return impl_->ctx_.params(); }
const GLLevelSchedule& GLContext::schedule() const { return impl_->schedule_; }
const GLHostContext& GLContext::host() const { return impl_->ctx_.host(); }

std::string gl_memory_report(const GLContext& ctx) {
    const auto pool = cuda_gl::gl_device_memory_pool_snapshot();
    size_t free_bytes = 0, total_bytes = 0, key_bytes = 0;
    GL_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const auto kinds = ctx.impl().ctx_.key_bytes_by_kind();
    for (const auto& [kind, bytes] : kinds) key_bytes += bytes;
    std::string out = "keys " + cuda_gl::gl_device_memory_size(key_bytes) + " (";
    for (const auto& [kind, bytes] : kinds)
        if (bytes || kind == "X rotations" || kind == "W rotations")
            out += kind + " " + cuda_gl::gl_device_memory_size(bytes) + ", ";
    out += "); pool used/reserved " +
           cuda_gl::gl_device_memory_size(pool.used_bytes) + "/" + cuda_gl::gl_device_memory_size(pool.reserved_bytes) + " of " +
           cuda_gl::gl_device_memory_size(pool.cap_bytes) + "; graph reserved " + cuda_gl::gl_device_memory_size(pool.graph_reserved_bytes) +
           "; device used " + cuda_gl::gl_device_memory_size(total_bytes - free_bytes) + " of " +
           cuda_gl::gl_device_memory_size(total_bytes);
    return out;
}

std::string gl_memory_phase_report(GLContext&) {
    GL_CUDA_CHECK(cudaDeviceSynchronize());
    const auto pool = cuda_gl::gl_device_memory_pool_snapshot();
    cuda_gl::gl_device_reset_memory_high_water();
    return "pool high used/reserved " + cuda_gl::gl_device_memory_size(pool.used_high_bytes) + "/" +
           cuda_gl::gl_device_memory_size(pool.reserved_high_bytes);
}

void gl_synchronize(GLContext&) { GL_CUDA_CHECK(cudaDeviceSynchronize()); }

GLPlaintext gl_encode(GLContext& ctx, const MyVector<Matrix>& input, size_t level, GLMessageEncodingState state) {
    require_level(ctx, level, "gl_encode");
    const bool xw = state == GLMessageEncodingState::xw();
    if (!xw && !(state == GLMessageEncodingState::xyw())) fail("Cuda slot plaintexts are xw or xyw");
    // An xw plaintext is the xyw encoding of M F with Y in coefficient form.
    MyVector<Matrix> planes = input;
    MyVector<Complex> slots;
    if (xw)
        for (auto& m : planes)
            for (auto& row : m) gl_y_dft_forward_inplace(ctx.host(), row, slots);
    return wrap(ctx.impl().ctx_.encode(planes, ctx.schedule().physical(level), ctx.schedule().at(level).scale,
                                       xw ? GLDomain::EvalXW : GLDomain::EvalXYW), level, state);
}

GLPlaintext gl_encode_rows(GLContext& ctx, const MyVector<MyVector<Complex>>& rows, size_t level) {
    const size_t n = ctx.params().getN();
    if (rows.size() != ctx.params().getPhi()) fail("gl_encode_rows: one row per W slot");
    MyVector<Matrix> input(rows.size(), Matrix(n, MyVector<Complex>(1)));
    for (size_t w = 0; w < rows.size(); ++w) {
        if (rows[w].size() != n) fail("gl_encode_rows: row width must be n");
        for (size_t y = 0; y < n; ++y) input[w][y][0] = rows[w][y];
    }
    return gl_encode(ctx, input, level, GLMessageEncodingState::xyw());
}

GLIfftOperand gl_ifft_encode(GLContext& ctx, const MyVector<Matrix>& operand, GLMessageEncodingState input,
                             GLMessageEncodingState output) {
    require_layouts(input, output, "gl_ifft_encode");
    if (operand.size() != ctx.params().getPhi()) fail("gl_ifft_encode: one matrix per W slot");
    return ctx.impl().ifft_encode(operand, input, output);
}

GLIfftOperand gl_ifft_encode(GLContext& ctx, const Matrix& shared_operand, GLMessageEncodingState input,
                             GLMessageEncodingState output) {
    require_layouts(input, output, "gl_ifft_encode");
    return ctx.impl().ifft_encode(std::span(&shared_operand, 1), input, output);
}

void gl_stage(GLContext& ctx, GLIfftOperand& op, bool release) {
    auto& d = device(op);
    if (!d.staged) {
        if (!d.payload) fail("gl_stage: the operand has no device payload");
        d.staged = ctx.impl().pin(d.bytes);
        GL_CUDA_CHECK(cudaMemcpy(d.staged.get(), d.payload.get(), d.bytes, cudaMemcpyDeviceToHost));
    }
    if (release) d.payload.reset();
}

void gl_stream_in(GLContext&, GLIfftOperand& next, GLIfftOperand& previous) {
    if (!(next.input() == previous.input()) || !(next.output() == previous.output()))
        fail("gl_stream_in: the operands' layouts differ");
    auto& to = device(next);
    auto& from = device(previous);
    if (!to.staged || !from.payload || to.bytes != from.bytes || to.blocks != from.blocks || to.rank != from.rank ||
        to.per_w != from.per_w || to.fp64 != from.fp64 ||
        to.coefficient_basis != from.coefficient_basis)
        fail("gl_stream_in: next must be staged and previous resident, of the same shape");
    GL_CUDA_CHECK(cudaMemcpyAsync(from.payload.get(), to.staged.get(), to.bytes, cudaMemcpyHostToDevice,
                                  cudaStreamPerThread));
    to.payload = std::move(from.payload);
}

void gl_stage(GLContext& ctx, GLPlaintext& pt, bool release) {
    GLDevicePlaintext& p = device(pt);
    if (!p.staged) {
        if (!p.poly) fail("gl_stage: the plaintext has no device payload");
        p.staged = ctx.impl().pin(p.staged_bytes = GLBackend::for_planes(p, [](int32_t*, size_t, size_t) {}));
        GLBackend::for_planes(p, [&](int32_t* plane, size_t offset, size_t bytes) {
            GL_CUDA_CHECK(cudaMemcpy(static_cast<char*>(p.staged.get()) + offset, plane, bytes, cudaMemcpyDeviceToHost));
        });
    }
    if (release) p.poly.reset(), p.shadow.reset();
}

void gl_stream_in(GLContext&, GLPlaintext& next, GLPlaintext& previous) {
    if (next.level() != previous.level() || !(next.state() == previous.state()))
        fail("gl_stream_in: the plaintexts' levels or layouts differ");
    GLDevicePlaintext &to = device(next), &from = device(previous);
    if (!to.staged || !from.poly || to.broadcast != from.broadcast || to.domain != from.domain ||
        GLBackend::for_planes(from, [](int32_t*, size_t, size_t) {}) != to.staged_bytes)
        fail("gl_stream_in: next must be staged and previous resident, of the same shape");
    GLBackend::for_planes(from, [&](int32_t* plane, size_t offset, size_t bytes) {
        GL_CUDA_CHECK(cudaMemcpyAsync(plane, static_cast<const char*>(to.staged.get()) + offset, bytes,
                                      cudaMemcpyHostToDevice, cudaStreamPerThread));
    });
    to.poly = std::move(from.poly);
    to.shadow = std::move(from.shadow);
}

GLCiphertext gl_encrypt(GLContext& ctx, const MyVector<Matrix>& input, size_t level, GLMessageEncodingState state,
                        bool upload) {
    require_level(ctx, level, "gl_encrypt");
    const GLLogicalLevel& l = ctx.schedule().at(level);
    auto& c = ctx.impl().ctx_;
    if (upload) return ctx.impl().wrap(c.encrypt_u32(input, l.q_count - 1, state, 0, l.sprout_bits, l.scale));
    return GLCiphertext(std::make_unique<GLCiphertextStorage>(
        GLDeviceCiphertext{}, &ctx.schedule(), c.encrypt_host(input, l.q_count - 1, state, 0, l.sprout_bits, l.scale)));
}

void gl_upload(GLContext& ctx, GLCiphertext& ct) {
    GLBackend& b = ctx.impl();
    if (GLCiphertextStorage& s = ct.storage(); s.fresh) ct = b.wrap(b.ctx_.upload(std::move(*s.fresh)));
    else if (s.offloaded) ct = b.wrap(b.restore(s));
}

void gl_offload(GLContext&, GLCiphertext& ct) {
    GLCiphertextStorage& off = ct.storage();
    if (off.offloaded) return;
    GLDeviceCiphertext& d = device(ct);
    size_t bytes = 0, offset = 0;
    GLBackend::stored_planes(d, [&](int32_t*, size_t b) { bytes += b; });
    off.offloaded = cuda_gl::gl_device_pinned_host(bytes);
    GL_CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    GLBackend::stored_planes(d, [&](int32_t* plane, size_t b) {
        GL_CUDA_CHECK(cudaMemcpy(static_cast<char*>(off.offloaded.get()) + offset, plane, b, cudaMemcpyDeviceToHost));
        offset += b;
    });
    for (auto& p : d.comps) {
        off.shapes.emplace_back(p ? p->limb_count() : 0, p ? p->y_extent() : 0);
        p.reset();
    }
}

void gl_prefetch(GLContext& ctx, GLCiphertext& ct) {
    GLCiphertextStorage& off = ct.storage();
    if (!off.offloaded || off.pending) return;
    ctx.impl().sweep();
    off.pending.emplace(ctx.impl().restore(off, &off.ready));
}

void gl_store(GLContext& ctx, GLCiphertext& target, GLCiphertext value) {
    GLCiphertextStorage* off = &target.storage();
    if (!off->offloaded) {
        target = std::move(value);
        return;
    }
    GLBackend& b = ctx.impl();
    GLDeviceCiphertext& d = device(value);
    size_t i = 0, offset = 0;
    for (auto& p : d.comps)
        if (std::pair<size_t, size_t>(p ? p->limb_count() : 0, p ? p->y_extent() : 0) != off->shapes.at(i++))
            fail("gl_store: the value's planes are not the offloaded ciphertext's");
    b.sweep();
    b.after_compute(b.copy_stream());
    b.stored_planes(d, [&](int32_t* plane, size_t bytes) {
        b.copy(static_cast<char*>(off->offloaded.get()) + offset, plane, bytes, cudaMemcpyDeviceToHost, true);
        offset += bytes;
    });
    const auto done = b.event();
    GL_CUDA_CHECK(cudaEventRecord(done.get(), b.copy_stream()));
    static_cast<cuda_gl::GLCiphertextMetadata&>(off->ct) = d;
    off->pending.reset();
    b.storing_.emplace_back(done, std::move(d));
}

void gl_release_programs(GLContext& ctx) {
    GL_CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    ctx.impl().ctx_.release_replay_programs();
}

MyVector<Matrix> gl_decrypt(GLContext& ctx, const GLCiphertext& ct) {
    auto& source = const_cast<GLDeviceCiphertext&>(device(ct));
    if (source.domain == GLDomain::EvalW) ctx.impl().to_domain(source, GLDomain::EvalXW);
    return ctx.impl().ctx_.decrypt(source);
}

GLCiphertext gl_clone(GLContext& ctx, const GLCiphertext& ct) {
    return ctx.impl().clone(ct);
}

GLProgram gl_capture(GLContext&, const std::function<void()>& body) {
    // The probe takes three quarters of the free device memory.
    auto graph = std::make_shared<cuda_gl::GLGraph>();
    size_t free = 0, total = 0;
    GL_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    graph->capture(body, free / 4 * 3);
    return {graph};
}
void gl_replay(GLContext&, const GLProgram& program) {
    static_cast<const cuda_gl::GLGraph*>(program.graph.get())->launch();
}
void gl_copy_inplace(GLContext& ctx, GLSliceCiphertext& dst, const GLSliceCiphertext& src) {
    if (dst.level() != src.level()) fail("gl_copy_inplace: the slices are at different levels");
    cuda_gl::gl_device_copy_into(device(dst), device(src));
}
