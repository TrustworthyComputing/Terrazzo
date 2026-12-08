#include "gl/ai/gl_ai_feed_forward.hpp"
#include "gl/ai/gl_ai_layernorm.hpp"

#include <stdexcept>

GLFeedForward gl_prepare_feed_forward(GLContext& ctx, GLOnes& ones, std::span<const double> w1,
                                      std::span<const double> b1,
                                      size_t in_features, size_t hidden_features, const GLPolynomial& activation,
                                      std::span<const double> w2, std::span<const double> b2, size_t out_features,
                                      size_t level) {
    const double c = 0.5 * (activation.lo + activation.hi), two_r = activation.hi - activation.lo;
    std::vector<double> w1_mapped(w1.begin(), w1.end()), b1_mapped(hidden_features, -c / two_r);
    for (double& v : w1_mapped) v /= two_r;
    for (size_t i = 0; i < b1.size(); ++i) b1_mapped[i] = (b1[i] - c) / two_r;
    const auto xw = GLMessageEncodingState::xw();
    const size_t activated = level - 1 - gl_polynomial_depth(activation);
    return {.up = gl_prepare_paired_linear(ctx, w1_mapped, in_features, hidden_features, b1_mapped, level, xw, xw,
                                           &ones, /*conjugate_output=*/true),
            .down = gl_prepare_paired_linear(ctx, w2, hidden_features, out_features, b2, activated, xw, xw, &ones),
            .activation = activation};
}

void gl_feed_forward_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> acc,
                                std::span<const GLCiphertext> input, const GLFeedForward& ffn,
                                const GLObserver& observe) {
    const auto ended = [&](const char* stage) { if (observe) observe(stage, {}); };
    const GLPairedLinear& down = ffn.down;
    if (acc.size() != down.out_tiles) throw std::invalid_argument("gl_feed_forward: output tile count");
    for (size_t k = 0; k < ffn.up.out_tiles; ++k) {
        GLCiphertext act = gl_paired_linear_tile(ctx, input, ffn.up, k);
        ended("FC1");
        std::optional<GLCiphertext> act_conj;
        gl_eval_poly_parts_inplace(ctx, act, ffn.activation, &act_conj);
        if (down.q.empty()) gl_add_inplace(ctx, act, *act_conj);
        ended("GELU");
        for (size_t t = 0; t < down.out_tiles; ++t) {
            if (down.q.empty()) gl_pcmm_accumulate(ctx, acc[t], {{act, down.p[t * down.in_tiles + k]}});
            else gl_pcmm_accumulate(ctx, acc[t], {{act, down.p[t * down.in_tiles + k]},
                                                  {*act_conj, down.q[t * down.in_tiles + k]}});
        }
        ended("FC2");
    }
    gl_paired_bias_accumulate(ctx, acc, down);
}

std::vector<GLCiphertext> gl_feed_forward(GLContext& ctx, std::span<const GLCiphertext> input,
                                          const GLFeedForward& ffn) {
    std::vector<GLPcmmAccumulator> acc(ffn.down.out_tiles);
    gl_feed_forward_accumulate(ctx, acc, input, ffn);
    return gl_pcmm_finish_all(ctx, acc);
}
