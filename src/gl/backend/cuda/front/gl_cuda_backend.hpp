#ifndef CUDA_GL_CUDA_BACKEND_HPP
#define CUDA_GL_CUDA_BACKEND_HPP

// The front API on the CUDA backend; the schedule maps logical levels onto the grafted physical layout.
#include "gl/api/gl_api.hpp"
#include "operations/arith/gl_device_weights_kernels.hpp"
#include "operations/core/gl_device_api.hpp"

#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

using cuda_gl::GLDeviceCiphertext;
using cuda_gl::GLDeviceContext;
using cuda_gl::GLDevicePlaintext;

[[noreturn]] inline void fail(const std::string& message) { throw std::invalid_argument("gl_api: " + message); }

// Interleaved complex payload: n x n FP32 shared, phi x n x n FP64 per W slot (per_w), or shared FP64 (fp64).
struct GLDeviceIfftOperand {
    std::shared_ptr<void> payload;
    std::shared_ptr<void> selectors;
    uint32_t blocks = 0;
    bool coefficient_basis = false;
    bool per_w = false;
    bool fp64 = false;
    // Nonzero: the payload is left (n x rank) times right (rank x n).
    uint32_t rank = 0;
    bool left_shared = false;
    std::shared_ptr<void> factor;
    size_t bytes = 0;
    std::shared_ptr<void> staged;
};

// An xw slot plaintext M is stored as M F.
inline GLDevicePlaintext& device(const GLPlaintext& pt) { return *static_cast<GLDevicePlaintext*>(pt.payload()); }
inline GLDeviceIfftOperand& device(const GLIfftOperand& op) { return *static_cast<GLDeviceIfftOperand*>(op.payload()); }
inline GLPlaintext wrap(GLDevicePlaintext pt, size_t level, GLMessageEncodingState state) {
    const long double scale = pt.scale;
    return GLPlaintext(std::make_shared<GLDevicePlaintext>(std::move(pt)), level, scale, state);
}

// On the device, or in host memory until gl_upload.
struct GLCiphertextStorage {
    GLDeviceCiphertext ct;
    const GLLevelSchedule* schedule = nullptr;
    std::optional<cuda_gl::GLHostCiphertext> fresh;
    std::shared_ptr<void> offloaded;
    std::vector<std::pair<size_t, size_t>> shapes;
    mutable std::optional<GLDeviceCiphertext> pending;
    mutable std::shared_ptr<CUevent_st> ready;
};

inline GLDeviceCiphertext& device(GLCiphertext& ct) {
    if (ct.storage().fresh || ct.storage().offloaded) fail("the ciphertext is in host memory: gl_upload it first");
    return ct.storage().ct;
}
inline const GLDeviceCiphertext& device(const GLCiphertext& ct) { return device(const_cast<GLCiphertext&>(ct)); }
// A slice is a one-plane (K=1) EvalXW ciphertext.
inline GLDeviceCiphertext& device(GLSliceCiphertext& s) { return s.storage().ct; }
inline const GLDeviceCiphertext& device(const GLSliceCiphertext& s) { return s.storage().ct; }

GLLevelSchedule schedule_of(const GLParamsConfig& desc);
// A Y line (one xw matrix row) to its slot order: M F row by row.
void gl_y_dft_forward_inplace(const GLHostContext& context, MyVector<Complex>& line, MyVector<Complex>& slots);

class GLBackend {
public:
    explicit GLBackend(const GLParamsConfig& params);

    GLDeviceCiphertext restore(const GLCiphertextStorage& off, std::shared_ptr<CUevent_st>* ready = nullptr);
    template <class F>
    static void stored_planes(GLDeviceCiphertext& d, F&& f) {
        for (auto& p : d.comps)
            for (size_t limb = 0; p && limb < p->limb_count(); ++limb)
                for (size_t part = 0; part < cuda_gl::GLDevicePoly3D::kPartCount; ++part)
                    f(p->plane(limb, part), p->plane_bytes());
    }
    void copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, bool async);
    std::shared_ptr<CUevent_st> event();
    cudaStream_t copy_stream();
    void after_compute(cudaStream_t stream);
    std::shared_ptr<CUstream_st> copy_stream_;
    std::vector<std::pair<std::shared_ptr<CUevent_st>, GLDeviceCiphertext>> storing_;
    void sweep();
    GLCiphertext clone(const GLCiphertext& ct);

    void add_inplace(GLCiphertext& lhs, const GLCiphertext& rhs, bool subtract);

    void mul_inplace(GLCiphertext& lhs, GLCiphertext& rhs, bool consume);
    void relinearize(GLDeviceCiphertext& c);
    // round(|c| * table scale) joins the rescale's prescale; a negative c subtracts from zero.
    void mul_const(GLDeviceCiphertext& c, double constant);
    // An exact drop, then per level one integer multiply and rescale onto the next table scale.
    void modswitch(GLDeviceCiphertext& c, size_t level);

    GLIfftOperand ifft_encode(std::span<const Matrix> operand, GLMessageEncodingState input,
                              GLMessageEncodingState output);
    // Payload L B R; if B is zero past its first m <= n / 2 rows (columns), only those are kept.
    std::unique_ptr<GLDeviceIfftOperand> factored(const Matrix& a, GLMessageEncodingState input,
                                                  GLMessageEncodingState output, bool coefficient_basis);
    MyVector<Complex> dense_payload(const Matrix& a, GLMessageEncodingState input, GLMessageEncodingState output);
    using Sides = std::pair<std::vector<Complex>, std::vector<Complex>>;
    // A and B of a bilinear image(E) = A E B, from unit probes; checked on a dense matrix.
    Sides bilinear_sides(const std::function<MyVector<Complex>(const Matrix&)>& image) const;
    Sides& tensor_factors(std::pair<bool, bool> layout, bool coefficient_basis, GLMessageEncodingState input,
                          GLMessageEncodingState output);
    std::shared_ptr<void> pin(size_t bytes);
    template <class F>
    static size_t for_planes(GLDevicePlaintext& pt, F&& f) {
        size_t offset = 0;
        using cuda_gl::GLDevicePoly3D;
        for (GLDevicePoly3D* poly : {pt.poly.get(), pt.shadow.get()})
            for (size_t i = 0; poly && i < poly->limb_count() * GLDevicePoly3D::kPartCount; ++i) {
                f(poly->plane(i / GLDevicePoly3D::kPartCount, i % GLDevicePoly3D::kPartCount), offset, poly->plane_bytes());
                offset += poly->plane_bytes();
            }
        return offset;
    }
    // The per-W payload is real-linear and a tensor product over X, Y and W, so block operands are synthesized per use.
    MyVector<Complex> payload_tile(const Matrix& folded, bool coefficient_basis);
    std::shared_ptr<void> block_selectors(std::span<const uint16_t> slot_block, size_t blocks, bool coefficient_basis);
    cuda_gl::GLIfftOperandView device_ifft_operand(const GLDeviceIfftOperand& op, long double scale, double magnitude,
                                                   cuda_gl::GLDeviceBuffer* expanded = nullptr) const;

    // CtS is a PCMM by F^-1 and StC one by F (F the Y DFT in slot order).
    void y_dft_inplace(GLCiphertext& ct, bool cts);
    // Keeps the input's table scale: the coefficients carry the ratio to the output level's scale.
    void eval_poly(GLDeviceCiphertext& c, const std::vector<double>& coeffs, bool parts = false,
                   GLDeviceCiphertext* conjugate = nullptr);

    void mul_integer(GLDeviceCiphertext& c, uint64_t k);

    GLSliceCiphertext sum_columns(const GLCiphertext& ct);
    GLSliceCiphertext clone(const GLSliceCiphertext& slice);
    void add_inplace(GLSliceCiphertext& lhs, const GLSliceCiphertext& rhs, bool subtract);
    const void* column_transform(size_t columns);
    struct MatrixState {
        std::shared_ptr<void> host;
        size_t rows = 0, cols = 0;
        std::array<std::shared_ptr<void>, 2> scale, signs;
        std::array<size_t, 2> width{1, 1};
        mutable cuda_gl::GLDeviceBuffer raw;
        mutable std::shared_ptr<CUevent_st> ready;
        size_t bytes() const { return rows * cols * sizeof(uint16_t); }
    };
    void prefetch_matrix(const void* state);
    cuda_gl::GLDeviceBuffer fold(const MatrixState& m);
    struct ViewState {
        std::shared_ptr<const MatrixState> matrix;
        std::shared_ptr<void> in, out;
        uint32_t in_count = 0, out_count = 0;
        bool transposed = false;
        double scale = 1.0;
        cuda_gl::GLWeightView on(const cuda_gl::GLDeviceBuffer& folded) const {
            return {static_cast<const float*>(folded.get()), uint32_t(matrix->cols),
                    static_cast<const int32_t*>(in.get()), static_cast<const int32_t*>(out.get()),
                    in_count, out_count, transposed, scale};
        }
    };
    ViewState view(const GLMatrixView& w);
    struct ColumnState {
        std::optional<cuda_gl::GLDeviceBuffer> device;
        ViewState source;
        uint32_t columns = 0, babies = 0, in_slices = 0, out_slices = 0;
        bool real_inputs = false;
        size_t bytes = 0;
    };
    void build_columns(const ColumnState& s, void* u);
    struct PcmmSides {
        std::shared_ptr<void> dense, perm, factor;
        bool monomial_left = false;
    };
    const PcmmSides& pcmm_sides(GLMessageEncodingState input, GLMessageEncodingState output);
    GLSliceCiphertext wrap_slice(GLDeviceCiphertext ct);

    GLCiphertext wrap(GLDeviceCiphertext ct);

    cuda_gl::GLRescalePlan rescale_plan(size_t from_level, size_t to_level) const;

    struct YRotation {
        std::map<std::tuple<bool, uint32_t, size_t>, size_t> offset;
        std::shared_ptr<int32_t> lut, factor;
        size_t at(bool y_eval, uint32_t table, size_t part) const {
            const auto it = offset.find({y_eval, table, part});
            if (it == offset.end()) fail("no Y rotation table for this limb");
            return it->second;
        }
    };

    static uint16_t fp16_bits(double x) {
        const double a = std::abs(x);
        int e = 0;
        const double m = std::frexp(a, &e);
        return static_cast<uint16_t>((std::signbit(x) ? 0x8000 : 0) |
                                     (a < 0x1p-14 ? static_cast<int>(std::ldexp(a, 24))
                                                  : ((e + 14) << 10) | static_cast<int>(std::ldexp(m, 11) - 1024.0)));
    }
    static void store(GLDeviceIfftOperand& device, std::vector<double> payload, bool fp64);
    static std::vector<double> interleaved(const MyVector<Complex>& values);
    template <class T>
    static std::shared_ptr<T> upload(const std::vector<T>& host) {
        const cuda_gl::GLDeviceBuffer owner = cuda_gl::gl_device_upload(host.data(), host.size() * sizeof(T));
        return std::shared_ptr<T>(owner, static_cast<T*>(owner.get()));
    }

    // Y -> Y^g (g = 5^k mod 4n): in coefficients Y^m goes to Y^(gm mod n) c^(gm div n), c = w_0^n.
    void build_y_rotations();

    std::pair<std::vector<size_t>, std::vector<uint8_t>> level_lists(size_t first, size_t end) const;

    void build_scale_table();
    long double table(size_t logical) const { return schedule_.at(logical).scale; }

    void negate(GLDeviceCiphertext& c);
    // Drops limbs and sprout bits only: ScaleDown reads the input's own scale.
    void prepare_bootstrap(GLDeviceCiphertext& c);
    // Exact reductions only: sprout bits are projected down, never grown.
    void drop_to(GLDeviceCiphertext& c, size_t level);
    long double step_factor(const GLDeviceCiphertext& c, size_t l, unsigned sprout_bits) const;

    void rescale_down(GLDeviceCiphertext& c, uint64_t extra = 1);

    void plane_product(GLDeviceCiphertext& l, const GLDeviceCiphertext& r);
    void land_on_table(GLDeviceCiphertext& c, size_t logical);

    // Labels on one table scale can differ in the last bit (different rescales).
    static void same_label(GLDeviceCiphertext& lhs, const GLDeviceCiphertext& rhs);
    static bool is_xw(const GLDeviceCiphertext& ct) { return ct.message_state == GLMessageEncodingState::xw(); }
    void to_domain(GLDeviceCiphertext& ct, GLDomain target);

    GLDeviceContext ctx_;
    GLLevelSchedule schedule_;
    std::optional<GLDeviceCiphertext> public_key_;
    std::optional<cuda_gl::GLDeviceBuffer> column_tx_;
    std::map<size_t, std::optional<cuda_gl::GLDeviceBuffer>> column_mw_;
    uint32_t flood_seed_[8]{};  // ChaCha20 key for sanitization floods, per-call nonce
    uint64_t flood_nonce_ = 0;
    std::map<size_t, YRotation> y_rotations_;
    std::map<std::pair<std::vector<uint16_t>, bool>, std::shared_ptr<void>> selector_cache_;
    std::map<std::vector<int32_t>, std::shared_ptr<void>> gather_cache_;
    std::map<std::pair<bool, bool>, PcmmSides> pcmm_sides_;
    std::map<std::pair<bool, bool>, Sides> tensor_factors_;
    std::map<std::tuple<bool, bool, bool, size_t>, std::shared_ptr<void>> factor_cache_;
    std::shared_ptr<void> stage_chunk_;
    size_t stage_size_ = 0, stage_used_ = 0;
    cuda_gl::GLRescalePlan table_;
    GLDeviceIfftOperand y_dft_matrix_[2];
};

inline void require_level(const GLContext& ctx, size_t level, const char* who) {
    if (level > ctx.schedule().top())
        fail(std::string(who) + ": logical level " + std::to_string(level) + " exceeds the schedule top " +
             std::to_string(ctx.schedule().top()));
}

template <class Ct>
void require_droppable(const Ct& ct, const char* who) {
    if (ct.level() == 0) fail(std::string(who) + ": the ciphertext is at level 0; bootstrap first");
}

template <class Ct>
void require_table_scale(const GLContext& ctx, const Ct& ct, const char* who) {
    const long double table = ctx.schedule().at(ct.level()).scale;
    if (std::abs(ct.scale() / table - 1.0L) > 1e-12L)
        fail(std::string(who) + ": the ciphertext is off its level's scale (" + std::to_string(double(ct.scale())) +
             " vs " + std::to_string(double(table)) + ")");
}

inline void require_xw(const GLCiphertext& ct, const char* who) {
    if (!(ct.state() == GLMessageEncodingState::xw())) fail(std::string(who) + ": needs an xw message");
}

inline void align_levels_mutable(GLContext& ctx, GLCiphertext& lhs, GLCiphertext& rhs) {
    if (lhs.level() > rhs.level()) ctx.impl().modswitch(device(lhs), rhs.level());
    if (rhs.level() > lhs.level()) ctx.impl().modswitch(device(rhs), lhs.level());
}

inline void require_layouts(GLMessageEncodingState input, GLMessageEncodingState output, const char* who) {
    for (const auto state : {input, output})
        if (!(state == GLMessageEncodingState::xw() || state == GLMessageEncodingState::xyw()))
            fail(std::string(who) + ": layouts are xw or xyw");
}

#endif  // CUDA_GL_CUDA_BACKEND_HPP
