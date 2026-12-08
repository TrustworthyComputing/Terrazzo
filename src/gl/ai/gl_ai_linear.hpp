#ifndef GL_AI_LINEAR_HPP
#define GL_AI_LINEAR_HPP

// Linear layers. Tile t holds features [2tn, 2tn + n) in the real part and [2tn + n, 2tn + 2n) in the imaginary part.

#include "gl/api/gl_api.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>

using GLObserver = std::function<void(const char* stage, std::span<const GLCiphertext>)>;

template <class Ct>
void gl_drop_to(GLContext& ctx, Ct& ct, size_t level) {
    if (ct.level() < level) throw std::invalid_argument("gl_ai: a ciphertext is below its planned level");
    if (ct.level() > level) gl_modswitch_inplace(ctx, ct, level);
}
template <class T>
void gl_push_unique(std::vector<T>& values, const std::type_identity_t<T>& value) {
    if (std::find(values.begin(), values.end(), value) == values.end()) values.push_back(value);
}
inline void gl_require_rotation(std::vector<int64_t>& keys, std::map<int64_t, size_t>& levels, int64_t step,
                                size_t level) {
    gl_push_unique(keys, step);
    size_t& at = levels[step];
    at = std::max(at, level);
}
template <class F>
GLPlaintext gl_column_plaintext(GLContext& ctx, const F& value, size_t level) {
    MyVector<MyVector<Complex>> c(ctx.params().getPhi(), MyVector<Complex>(ctx.params().getN()));
    for (size_t w = 0; w < c.size(); ++w)
        for (size_t x = 0; x < c[w].size(); ++x) c[w][x] = value(x, w);
    return gl_encode_column(ctx, c, level);
}

std::vector<MyVector<Matrix>> gl_pack_features(const GLContext& ctx, std::span<const double> values,
                                               size_t features, size_t blocks = 1);
std::vector<double> gl_decrypt_features(GLContext& ctx, std::span<const GLCiphertext> tiles, size_t features,
                                        size_t blocks = 1);

// All-ones xw messages, one fresh column per level; ones * B repeats B's first row.
using GLOnes = std::map<size_t, GLSliceCiphertext>;
const GLSliceCiphertext& gl_ones(GLContext& ctx, GLOnes& ones, size_t level);

// x * g = z diag(u) + conj(z) diag(v), u = (g_re + g_im) / 2, v = (g_re - g_im) / 2.
struct GLPairedScale {
    std::vector<GLIfftOperand> u, v;
};
GLPairedScale gl_prepare_paired_scale(GLContext& ctx, std::span<const double> scale, GLMessageEncodingState input,
                                      GLMessageEncodingState output);
void gl_paired_scale_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> acc,
                                std::span<const GLCiphertext> tiles, const GLPairedScale& scale);

// y = x W + b: per output tile sum_j z_j P + conj(z_j) Q.
struct GLPairedLinear {
    size_t in_tiles = 0, out_tiles = 0;
    std::vector<GLIfftOperand> p, q;  // [out tile][in tile]; q empty when Q is P
    std::vector<GLIfftOperand> bias;
    const GLSliceCiphertext* ones = nullptr;
    // q holds conj(Q): one conjugate per output instead of one per input.
    bool conjugate_output = false;
    size_t blocks = 1, babies = 1;
    bool real_inputs = false, real_outputs = false;
    GLMatrixView source;
    GLMessageEncodingState input{}, output{};
};

GLPairedLinear gl_prepare_paired_linear(GLContext& ctx, std::span<const double> weight, size_t in_features,
                                        size_t out_features, std::span<const double> bias, size_t level,
                                        GLMessageEncodingState input, GLMessageEncodingState output,
                                        GLOnes* ones = nullptr, bool conjugate_output = false);
void gl_paired_bias_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> acc, const GLPairedLinear& layer,
                               size_t first = 0);
void gl_paired_linear_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> acc,
                                 std::span<const GLCiphertext> input, const GLPairedLinear& layer);
std::vector<GLCiphertext> gl_pcmm_finish_all(GLContext& ctx, std::span<GLPcmmAccumulator> acc);
// Output tile k of a conjugate_output layer.
GLCiphertext gl_paired_linear_tile(GLContext& ctx, std::span<const GLCiphertext> input, const GLPairedLinear& layer,
                                   size_t k);

// W slot s holds block s / E of example s mod E (E = phi / blocks).
GLPairedLinear gl_prepare_blocked_linear(GLContext& ctx, const GLMatrixView& w, GLMessageEncodingState input,
                                         GLMessageEncodingState output, size_t blocks, size_t babies,
                                         bool real_inputs = false, bool real_outputs = false);
void gl_stream_in(GLContext& ctx, GLPairedLinear& next, GLPairedLinear& previous);
std::vector<int64_t> gl_blocked_linear_rotations(size_t phi, size_t blocks, size_t babies);
std::vector<GLCiphertext> gl_blocked_babies(GLContext& ctx, const GLCiphertext& tile, const GLPairedLinear& layer);
void gl_blocked_linear_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> giants,
                                  std::span<const GLCiphertext> babies, const GLPairedLinear& layer, size_t k,
                                  size_t j);
GLCiphertext gl_blocked_linear_finish(GLContext& ctx, std::span<GLPcmmAccumulator> giants,
                                      const GLPairedLinear& layer);
GLCiphertext gl_blocked_linear_tile(GLContext& ctx, std::span<const GLCiphertext> babies,
                                    const GLPairedLinear& layer, size_t k);

// Slice linears: each slice is a row of the W-blocked layout.
struct GLSliceLinear {
    size_t in_slices = 0, out_slices = 0, babies = 0, blocks = 0;
    bool real_inputs = false;
    GLColumnTable table;  // [out slice][giant][input slice][P babies, then Q babies]
};

void gl_slice_linear_requirements(GLRequirements& req, size_t phi, size_t blocks, size_t babies, size_t level);
GLSliceLinear gl_prepare_slice_linear(GLContext& ctx, const GLMatrixView& w, size_t blocks, size_t babies,
                                      bool real_inputs = false);
std::vector<GLSliceCiphertext> gl_slice_babies(GLContext& ctx, std::span<const GLSliceCiphertext> x,
                                               const GLSliceLinear& layer);
std::vector<GLSliceCiphertext> gl_slice_linear(GLContext& ctx, std::span<const GLSliceCiphertext> babies,
                                               const GLSliceLinear& layer);
// Returns copies of the outputs: the program's own are overwritten by its next replay.
struct GLSliceProgram {
    std::vector<GLSliceCiphertext> inputs, outputs;
    GLProgram program;
};
using GLSliceBody = std::function<std::vector<GLSliceCiphertext>(std::span<const GLSliceCiphertext>)>;
std::vector<GLSliceCiphertext> gl_run_slice_program(GLContext& ctx, GLSliceProgram& program,
                                                    std::span<const GLSliceCiphertext> x, const GLSliceBody& body);
// sum_i rot_x(slices[i], i) as a tree of doubling X rotations.
GLSliceCiphertext gl_pack_rows(GLContext& ctx, std::vector<GLSliceCiphertext> slices);

#endif  // GL_AI_LINEAR_HPP
