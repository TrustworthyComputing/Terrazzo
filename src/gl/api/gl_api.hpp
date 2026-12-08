#ifndef GL_API_HPP
#define GL_API_HPP

// GL front API over the CUDA backend; levels are logical levels of the context's schedule.

#include "gl/ciphertext/gl_ciphertext.hpp"
#include "gl/context/gl_context.hpp"
#include "gl/parameters/gl_params.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <complex>
#include <span>
#include <utility>
#include <vector>

// Ciphertexts at a level carry exactly its scale (scale_{l-1} = scale_l^2 prescale / divisor).
struct GLLogicalLevel {
    size_t q_count = 0;
    uint8_t sprout_bits = 0;
    long double scale = 0.0L;
};

// Logical levels bottom-up from application level 0.
struct GLLevelSchedule {
    std::vector<GLLogicalLevel> levels;
    size_t application_top = 0;

    size_t top() const { return levels.size() - 1; }
    const GLLogicalLevel& at(size_t logical) const;
    size_t physical(size_t logical) const { return at(logical).q_count - 1; }
    size_t logical(size_t physical) const;
};

enum class GLBootstrapKind { EvalModReal, EvalModComplex };

// Real kinds take xw messages, the complex kind xyw. interval.normalize returns t = (x - center) / radius instead.
struct GLBootstrapRequest {
    GLBootstrapKind kind = GLBootstrapKind::EvalModComplex;
    GLInterval interval;
    // Lowest output level needed (unset: the application top).
    std::optional<size_t> level;
};

// p(x) = sum_k chebyshev[k] T_k(t), t = (2x - lo - hi) / (hi - lo).
struct GLPolynomial {
    std::vector<double> chebyshev;
    double lo = -1.0;
    double hi = 1.0;
};

struct GLCiphertextStorage;

class GLCiphertext {
public:
    explicit GLCiphertext(std::unique_ptr<GLCiphertextStorage> storage);
    GLCiphertext(GLCiphertext&&) noexcept;
    GLCiphertext& operator=(GLCiphertext&&) noexcept;
    ~GLCiphertext();

    size_t level() const;  // logical
    long double scale() const;
    GLMessageEncodingState state() const;

    GLCiphertextStorage& storage() { return *storage_; }
    const GLCiphertextStorage& storage() const { return *storage_; }

private:
    std::unique_ptr<GLCiphertextStorage> storage_;
};

// One Y plane of an xw ciphertext: one column of n values per W slot.
class GLSliceCiphertext : private GLCiphertext {
public:
    using GLCiphertext::GLCiphertext;
    using GLCiphertext::level;
    using GLCiphertext::scale;
    using GLCiphertext::storage;
};

// A PCMM operand encoded through the IFFT stage only, rounded at each product's level and scale.
class GLIfftOperand {
public:
    GLIfftOperand(std::shared_ptr<void> payload, GLMessageEncodingState input, GLMessageEncodingState output)
        : payload_(std::move(payload)), input_(input), output_(output) {}

    GLMessageEncodingState input() const { return input_; }
    GLMessageEncodingState output() const { return output_; }

    void* payload() const { return payload_.get(); }

private:
    std::shared_ptr<void> payload_;
    GLMessageEncodingState input_, output_;
};

class GLPlaintext {
public:
    GLPlaintext(std::shared_ptr<void> payload, size_t level, long double scale, GLMessageEncodingState state)
        : payload_(std::move(payload)), level_(level), scale_(scale), state_(state) {}

    size_t level() const { return level_; }
    long double scale() const { return scale_; }
    GLMessageEncodingState state() const { return state_; }

    void* payload() const { return payload_.get(); }

private:
    std::shared_ptr<void> payload_;
    size_t level_;
    long double scale_;
    GLMessageEncodingState state_;
};

size_t gl_application_top(const GLParamsRequest& request);

class GLBackend;
class GLContext {
public:
    explicit GLContext(const GLParamsRequest& request);
    ~GLContext();
    GLContext(GLContext&&) noexcept;
    GLContext& operator=(GLContext&&) noexcept;

    const GLParams& params() const;
    const GLLevelSchedule& schedule() const;
    const GLHostContext& host() const;
    GLBackend& impl() { return *impl_; }
    const GLBackend& impl() const { return *impl_; }
    // When set, each bootstrap synchronizes and adds its time in ms here.
    double* bootstrap_ms = nullptr;

private:
    std::unique_ptr<GLBackend> impl_;
};

// Level-consuming operations rescale once, to the next level down; binary operations first switch the higher operand
// down.

void gl_synchronize(GLContext& ctx);
std::string gl_memory_report(const GLContext& ctx);
// Device memory high-water marks since the previous phase report, then a reset.
std::string gl_memory_phase_report(GLContext& ctx);

// Encode, encrypt, decrypt
GLPlaintext gl_encode(GLContext& ctx, const MyVector<Matrix>& input, size_t level,
                      GLMessageEncodingState state = GLMessageEncodingState::xyw());
// One row per W slot, broadcast across the X rows (xyw entrywise products).
GLPlaintext gl_encode_rows(GLContext& ctx, const MyVector<MyVector<Complex>>& rows, size_t level);
// Nearest binary16 value (ties to even); |x| <= 65504.
double gl_fp16(double x);
// Right operand A of gl_pcmm, M -> M A.
GLIfftOperand gl_ifft_encode(GLContext& ctx, const MyVector<Matrix>& operand,
                             GLMessageEncodingState input = GLMessageEncodingState::xyw(),
                             GLMessageEncodingState output = GLMessageEncodingState::xyw());
GLIfftOperand gl_ifft_encode(GLContext& ctx, const Matrix& shared_operand,
                             GLMessageEncodingState input = GLMessageEncodingState::xyw(),
                             GLMessageEncodingState output = GLMessageEncodingState::xyw());
// gl_stage keeps a pinned host copy (release frees the device copy); gl_stream_in copies next's payload into
// previous's.
void gl_stage(GLContext& ctx, GLIfftOperand& op, bool release);
void gl_stream_in(GLContext& ctx, GLIfftOperand& next, GLIfftOperand& previous);
void gl_stage(GLContext& ctx, GLPlaintext& pt, bool release);
void gl_stream_in(GLContext& ctx, GLPlaintext& next, GLPlaintext& previous);
// upload = false keeps the ciphertext in host memory until gl_upload.
GLCiphertext gl_encrypt(GLContext& ctx, const MyVector<Matrix>& input, size_t level,
                        GLMessageEncodingState state = GLMessageEncodingState::xyw(), bool upload = true);
void gl_upload(GLContext& ctx, GLCiphertext& ct);
// Drops the captured programs (each rebuilt at its next use).
void gl_release_programs(GLContext& ctx);
// Moves a device ciphertext to pinned host memory until gl_upload.
void gl_offload(GLContext& ctx, GLCiphertext& ct);
// Starts an offloaded ciphertext's device copy for its next gl_clone.
void gl_prefetch(GLContext& ctx, GLCiphertext& ct);
void gl_store(GLContext& ctx, GLCiphertext& target, GLCiphertext value);
MyVector<Matrix> gl_decrypt(GLContext& ctx, const GLCiphertext& ct);
GLCiphertext gl_clone(GLContext& ctx, const GLCiphertext& ct);

// Addition
void gl_add_inplace(GLContext& ctx, GLCiphertext& lhs, const GLCiphertext& rhs);
void gl_sub_inplace(GLContext& ctx, GLCiphertext& lhs, const GLCiphertext& rhs);
void gl_add_plain_inplace(GLContext& ctx, GLCiphertext& ct, const GLPlaintext& pt);
void gl_add_const_inplace(GLContext& ctx, GLCiphertext& ct, double constant);

// Entrywise products, relinearized and rescaled; consume_rhs lets the backend reuse rhs.
void gl_mul_inplace(GLContext& ctx, GLCiphertext& lhs, GLCiphertext& rhs, bool consume_rhs = false);
void gl_square_inplace(GLContext& ctx, GLCiphertext& ct);
void gl_mul_plain_inplace(GLContext& ctx, GLCiphertext& ct, const GLPlaintext& pt);
void gl_mul_const_inplace(GLContext& ctx, GLCiphertext& ct, double constant);
// Exact: no level.
void gl_mul_integer_inplace(GLContext& ctx, GLCiphertext& ct, uint64_t k);
// sum_k lhs_k * rhs_k: one relinearization and rescale at the finish.
struct GLMulAccumulator {
    std::optional<GLCiphertext> partial;
};
void gl_mul_accumulate(GLContext& ctx, GLMulAccumulator& acc, const GLCiphertext& lhs, const GLCiphertext& rhs);
GLSliceCiphertext gl_mul_finish_columns(GLContext& ctx, GLMulAccumulator&& acc);

// Levels
void gl_modswitch_inplace(GLContext& ctx, GLCiphertext& ct, size_t level);

// Matrix products: U * (c A) for U in the operand's input layout.
GLCiphertext gl_pcmm(GLContext& ctx, const GLCiphertext& ct, const GLIfftOperand& operand, double prefactor = 1.0);
GLCiphertext gl_pcmm(GLContext& ctx, GLCiphertext&& ct, const GLIfftOperand& operand, double prefactor = 1.0);
struct GLPcmmTerm {
    GLPcmmTerm(const GLCiphertext& c, const GLIfftOperand& a, double factor = 1.0)
        : ct(c), operand(a), prefactor(factor) {}

    const GLCiphertext& ct;
    const GLIfftOperand& operand;
    double prefactor = 1.0;
    bool consume = false;
};
// sum_k U_k * A_k, rescaled once by gl_pcmm_finish; the first terms fix the level.
struct GLPcmmAccumulator {
    std::optional<GLCiphertext> partial;
    size_t level = 0;
    GLMessageEncodingState output;
};
void gl_pcmm_accumulate(GLContext& ctx, GLPcmmAccumulator& acc, const std::vector<GLPcmmTerm>& terms);
GLCiphertext gl_pcmm_finish(GLContext& ctx, GLPcmmAccumulator&& acc);
// U * V^H, relinearized.
GLCiphertext gl_ccmm(GLContext& ctx, GLCiphertext& lhs, GLCiphertext& rhs, bool consume = false);

// Conjugation and transposition
void gl_conjugate_inplace(GLContext& ctx, GLCiphertext& ct);
GLCiphertext gl_conjugate(GLContext& ctx, const GLCiphertext& ct);
void gl_conj_transpose_inplace(GLContext& ctx, GLCiphertext& ct);
void gl_transpose_inplace(GLContext& ctx, GLCiphertext& ct);

// Rotations
void gl_rotate_x_inplace(GLContext& ctx, GLCiphertext& ct, int64_t step);  // rows
void gl_rotate_y_inplace(GLContext& ctx, GLCiphertext& ct, int64_t step);  // columns: key-free, no level
void gl_rotate_w_inplace(GLContext& ctx, GLCiphertext& ct, int64_t step);  // across the matrices

// Exact, no level.
void gl_mul_i_inplace(GLContext& ctx, GLCiphertext& ct);

// Real parts: z = a + i b packs two real tensors; doubled = true returns (2a, 2b) at no level.
std::pair<GLCiphertext, GLCiphertext> gl_split_real(GLContext& ctx, const GLCiphertext& z, bool doubled = false);
// a + i b, no level.
GLCiphertext gl_merge_real(GLContext& ctx, const GLCiphertext& a, const GLCiphertext& b);

// Y coefficient/slot transforms
void gl_y_cts_inplace(GLContext& ctx, GLCiphertext& ct);  // xw -> xyw
void gl_y_stc_inplace(GLContext& ctx, GLCiphertext& ct);  // xyw -> xw

// Polynomials: ceil(log2(degree + 1)) levels for xw, ceil(log2 degree) + 1 for xyw, plus one for the interval map
// unless input_normalized.
void gl_eval_poly_inplace(GLContext& ctx, GLCiphertext& ct, const GLPolynomial& poly,
                          bool input_normalized = false);
// p on both real parts of z = a + i b holding doubled t: z <- p(2a) + i p(2b).
void gl_eval_poly_parts_inplace(GLContext& ctx, GLCiphertext& z, const GLPolynomial& poly,
                                std::optional<GLCiphertext>* conjugate = nullptr);

// Column sums and slices
GLSliceCiphertext gl_sum_columns(GLContext& ctx, const GLCiphertext& ct);
// Column y of every matrix (no key, no level).
GLSliceCiphertext gl_extract_column(GLContext& ctx, const GLCiphertext& ct, size_t y);
GLCiphertext gl_broadcast_columns(GLContext& ctx, const GLSliceCiphertext& slice);
// Column y is the slice, every other column zero (no key, no level).
GLCiphertext gl_place_column(GLContext& ctx, const GLSliceCiphertext& slice, size_t y);
MyVector<MyVector<Complex>> gl_decrypt(GLContext& ctx, const GLSliceCiphertext& slice);
GLSliceCiphertext gl_clone(GLContext& ctx, const GLSliceCiphertext& slice);
void gl_add_inplace(GLContext& ctx, GLSliceCiphertext& lhs, const GLSliceCiphertext& rhs);
void gl_sub_inplace(GLContext& ctx, GLSliceCiphertext& lhs, const GLSliceCiphertext& rhs);
void gl_add_const_inplace(GLContext& ctx, GLSliceCiphertext& slice, double constant);
void gl_mul_inplace(GLContext& ctx, GLSliceCiphertext& lhs, const GLSliceCiphertext& rhs);
void gl_square_inplace(GLContext& ctx, GLSliceCiphertext& slice);
void gl_mul_const_inplace(GLContext& ctx, GLSliceCiphertext& slice, double constant);
void gl_modswitch_inplace(GLContext& ctx, GLSliceCiphertext& slice, size_t level);
void gl_rotate_w_inplace(GLContext& ctx, GLSliceCiphertext& slice, int64_t step);  // across the columns
void gl_rotate_x_inplace(GLContext& ctx, GLSliceCiphertext& slice, int64_t step);  // across the rows
void gl_conjugate_inplace(GLContext& ctx, GLSliceCiphertext& slice);
void gl_mul_i_inplace(GLContext& ctx, GLSliceCiphertext& slice);  // no level
// Weights built on the device
struct GLMatrixAxis {
    std::vector<double> scale, signs;
};
struct GLMatrix {
    std::shared_ptr<void> state;
    size_t rows = 0, cols = 0;
};
GLMatrix gl_stage_matrix(GLContext& ctx, std::span<const double> values, size_t rows, size_t cols,
                         const GLMatrixAxis& row = {}, const GLMatrixAxis& col = {});
GLMatrix gl_matrix_rows(GLContext& ctx, const GLMatrix& m, size_t first, size_t count);
void gl_prefetch(GLContext& ctx, const GLMatrix& m);
// The (in x out) map w(i, o) = scale m(in[i], out[o]); index -1 is zero.
struct GLMatrixView {
    GLMatrix matrix;
    std::vector<int32_t> in, out;
    bool transposed = false;
    double scale = 1.0;
    size_t inputs() const { return in.empty() ? (transposed ? matrix.cols : matrix.rows) : in.size(); }
    size_t outputs() const { return out.empty() ? (transposed ? matrix.rows : matrix.cols) : out.size(); }
};
struct GLColumnTable {
    std::shared_ptr<void> state;
    size_t plaintexts = 0, columns = 0;
};
GLColumnTable gl_prepare_columns(GLContext& ctx, const GLMatrixView& w, size_t columns, size_t babies,
                                 size_t in_slices, size_t out_slices, bool real_inputs);
void gl_stage(GLContext& ctx, GLColumnTable& table, bool release);
void gl_stream_in(GLContext& ctx, GLColumnTable& next, GLColumnTable& previous);
void gl_prefetch(GLContext& ctx, GLColumnTable& table);
void gl_prepare_blocks(GLContext& ctx, const GLMatrixView& w, size_t blocks, size_t babies, size_t in_tiles,
                       size_t out_tiles, bool real_inputs, bool real_outputs, GLMessageEncodingState input,
                       GLMessageEncodingState output, std::vector<GLIfftOperand>& p, std::vector<GLIfftOperand>& q);
// sum_k pt_{first + k} * slices[k], the plaintexts built on the device: one level.
GLSliceCiphertext gl_columns_dot(GLContext& ctx, const GLColumnTable& table, size_t first,
                                 std::span<const GLSliceCiphertext* const> slices);
void gl_eval_poly_inplace(GLContext& ctx, GLSliceCiphertext& slice, const GLPolynomial& poly,
                          bool input_normalized = false);
// The slice applied to every column; the product takes one level.
void gl_add_inplace(GLContext& ctx, GLCiphertext& ct, const GLSliceCiphertext& slice);
void gl_sub_inplace(GLContext& ctx, GLCiphertext& ct, const GLSliceCiphertext& slice);
void gl_mul_inplace(GLContext& ctx, GLCiphertext& ct, const GLSliceCiphertext& slice);

// Captured programs: body as a CUDA graph, run eagerly once first; it may not free outside memory or wait on the host.
struct GLProgram {
    std::shared_ptr<void> graph;
    explicit operator bool() const { return graph != nullptr; }
};
GLProgram gl_capture(GLContext& ctx, const std::function<void()>& body);
void gl_replay(GLContext& ctx, const GLProgram& program);
void gl_copy_inplace(GLContext& ctx, GLSliceCiphertext& dst, const GLSliceCiphertext& src);

// Bootstrap
void gl_bootstrap_inplace(GLContext& ctx, GLCiphertext& ct, const GLBootstrapRequest& request = {});
// EvalMod refresh of a slice, returned at the application top.
void gl_bootstrap_inplace(GLContext& ctx, GLSliceCiphertext& slice, const GLBootstrapRequest& request = {});
// Two real xw messages as one complex bootstrap of a + i b where possible.
void gl_bootstrap_pair_inplace(GLContext& ctx, GLCiphertext& a, GLCiphertext& b, const GLBootstrapRequest& request);
void gl_bootstrap_pair_inplace(GLContext& ctx, GLSliceCiphertext& a, GLSliceCiphertext& b,
                               const GLBootstrapRequest& request);

// Exact bits for the key holder
GLPlaintext gl_encode_column(GLContext& ctx, const MyVector<MyVector<Complex>>& columns, size_t level);
void gl_mul_plain_inplace(GLContext& ctx, GLSliceCiphertext& slice, const GLPlaintext& pt);
void gl_add_plain_inplace(GLContext& ctx, GLSliceCiphertext& slice, const GLPlaintext& pt);  // no level
// High-precision noise cleaning (Li, Hong and Wei, ePrint 2026/2675) of a slice within input_bound of 0 or 1.
double gl_clean_inplace(GLContext& ctx, GLSliceCiphertext& slice, double input_bound, size_t sd_bits = 128);
// Sanitization, flood then round (Passelegue and Stehle); needs GLRequirements::public_key, ends at level 0.
void gl_sanitize_inplace(GLContext& ctx, GLSliceCiphertext& slice, double coefficient_bound, size_t sd_bits = 128);

#endif  // GL_API_HPP
