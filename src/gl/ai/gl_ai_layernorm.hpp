#ifndef GL_AI_LAYERNORM_HPP
#define GL_AI_LAYERNORM_HPP

// LayerNorm over packed xw tiles: row statistics as column sums, the inverse root on a slice.

#include "gl/api/gl_api.hpp"

#include <cstddef>
#include <functional>
#include <span>

GLPolynomial gl_chebyshev_fit(const std::function<double(double)>& f, double lo, double hi, size_t count);
// Remez minimax fit. relative: error weighted by 1 / |f|; even: fitted in T_2k.
GLPolynomial gl_minimax_fit(const std::function<double(double)>& f, double lo, double hi, size_t count,
                            bool even = false, bool relative = false);
size_t gl_polynomial_depth(const GLPolynomial& p);
size_t gl_polynomial_levels(const GLPolynomial& p);

// The input holds x / (2 features c); the output is d c / sqrt(variance + epsilon).
struct GLLayerNorm {
    size_t features = 0;
    double deviation_scale = 1.0;
    double epsilon = 1e-12;
    GLPolynomial inverse_root;
    bool bootstrap_variance = false;
    bool newton = true;
    // false: RMSNorm.
    bool center = true;
    size_t w_blocks = 1;
    double block_bound = 0.0;
    size_t square_gain = 1, root_gain = 1;

    double input_divisor() const { return center ? 2.0 * static_cast<double>(features) * deviation_scale : 1.0; }
    GLInterval bootstrap_interval() const;
    size_t bootstrap_level(size_t input_level) const;
};

GLInterval gl_symmetric_interval(double bound);

GLLayerNorm gl_layernorm_config(size_t features, double variance_min, double variance_max, size_t degree,
                                double epsilon);

GLLayerNorm gl_rmsnorm_config(size_t features, double mean_square_min, double mean_square_max,
                              double block_square_max, size_t degree, double epsilon, bool bootstrap_variance,
                              size_t w_blocks);

void gl_sum_rows(GLContext& ctx, GLSliceCiphertext& s);

void gl_layernorm_inplace(GLContext& ctx, std::span<GLCiphertext> tiles, const GLLayerNorm& config);
void gl_layernorm_inplace(GLContext& ctx, GLSliceCiphertext& x, const GLLayerNorm& config);

#endif  // GL_AI_LAYERNORM_HPP
