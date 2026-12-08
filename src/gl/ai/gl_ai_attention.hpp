#ifndef GL_AI_ATTENTION_HPP
#define GL_AI_ATTENTION_HPP

#include "gl/ai/gl_ai_linear.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

// Row softmax: y = exp(x / 2^R), then R rounds of y <- (y / |y|)^2.
struct GLSoftmax {
    GLPolynomial exponential;
    std::vector<GLPolynomial> inverse_root;
    // A pair's bootstrap moves imaginary noise, amplified by the inverse root, into its partner.
    bool unpaired_last_round = false;
    size_t output_level = 0;
    // 0: the application top.
    size_t top = 0;

    std::vector<GLInterval> bootstrap_intervals() const;
    std::vector<size_t> bootstrap_levels(size_t top) const;
};

// With `sink`, every row also sees an implicit score-0 column.
void gl_softmax_inplace(GLContext& ctx, std::span<GLCiphertext> scores, std::span<const GLSoftmax* const> configs,
                        std::vector<GLSliceCiphertext>* sink = nullptr);
void gl_softmax_inplace(GLContext& ctx, std::span<GLSliceCiphertext> scores, std::span<const GLSoftmax* const> configs,
                        std::vector<GLSliceCiphertext>* sink = nullptr);

struct GLAttention {
    std::vector<GLPairedLinear> query, key, value, output;
    std::vector<GLSoftmax> softmax;
    std::optional<GLPlaintext> mask, fill, sink_key, sink_value;
};

GLPlaintext gl_key_mask(GLContext& ctx, std::span<const size_t> valid, size_t level, double fill);

void gl_attention_accumulate(GLContext& ctx, std::span<GLPcmmAccumulator> acc, std::span<const GLCiphertext> hidden,
                             const GLAttention& attention, size_t numerator_level, const GLObserver& observe = {});

#endif  // GL_AI_ATTENTION_HPP
