#ifndef GL_AI_FEED_FORWARD_HPP
#define GL_AI_FEED_FORWARD_HPP

// act(x W1 + b1) W2 + b2, or gated (act(x Wg) * (x W1)) W2.

#include "gl/ai/gl_ai_linear.hpp"

#include <cstddef>
#include <span>
#include <vector>

struct GLFeedForward {
    GLPairedLinear gate, up, down;
    GLPolynomial activation;
};

GLFeedForward gl_prepare_feed_forward(GLContext& ctx, GLOnes& ones, std::span<const double> w1,
                                      std::span<const double> b1,
                                      size_t in_features, size_t hidden_features, const GLPolynomial& activation,
                                      std::span<const double> w2, std::span<const double> b2, size_t out_features,
                                      size_t level);

// Streams the hidden tiles: one hidden tile and its conjugate live at a time.
void gl_feed_forward_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> acc,
                                std::span<const GLCiphertext> input, const GLFeedForward& ffn,
                                const GLObserver& observe = {});
std::vector<GLCiphertext> gl_feed_forward(GLContext& ctx, std::span<const GLCiphertext> input,
                                          const GLFeedForward& ffn);

#endif  // GL_AI_FEED_FORWARD_HPP
