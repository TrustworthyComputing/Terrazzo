#ifndef GL_AI_ARGMAX_HPP
#define GL_AI_ARGMAX_HPP

// The key holder's argmax as exact bits: comparison, cleaning, flooding. Sign fit after ePrint 2020/834.

#include "gl/api/gl_api.hpp"

#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

struct GLMinimaxComp {
    std::vector<GLPolynomial> stages;
    double bound = 0.0;
    size_t depth = 0;
};

GLMinimaxComp gl_minimax_comp(double alpha, double gap, size_t depth, double margin);

struct GLArgmaxParams {
    // Scores within [-bound / 2, bound / 2], differences within [-bound, bound].
    double bound = 1.0;
    // Exact for differences of at least gap * bound.
    double gap = 1.0 / 360;
    GLInterval bit_interval{-0.25, 1.25};
    double refresh_error = 0x1p-17;  // real slice refresh error
    double clean_input_bound = 0x1p-12;
    size_t sd_bits = 128;  // flood statistical distance (bits)
};

struct GLArgmax {
    GLArgmaxParams params;
    GLMinimaxComp step;
    size_t preclean_steps = 0;
    bool mid_refresh = false;
    std::optional<GLPlaintext> output_mask;
    size_t slices = 0, level = 0;
    std::vector<std::pair<int64_t, int64_t>> steps;
    std::optional<GLPlaintext> winners;
    std::optional<GLPlaintext> last_row;
    std::vector<GLPlaintext> padding;
    std::vector<size_t> offsets;
};

void gl_argmax_requirements(GLRequirements& req, const GLArgmaxParams& params);
GLArgmax gl_prepare_sign(GLContext& ctx, const GLArgmaxParams& params, size_t rows = 1);

using GLArgmaxObserver = std::function<void(const char* stage, const GLSliceCiphertext&)>;
std::pair<GLSliceCiphertext, double> gl_private_argmax(GLContext& ctx, const GLSliceCiphertext& input,
                                                       const GLArgmax& argmax, const GLArgmaxObserver& observe = {});

void gl_tournament_requirements(GLRequirements& req, const GLArgmaxParams& params,
                                std::span<const std::pair<int64_t, int64_t>> steps, size_t level);
GLArgmax gl_prepare_tournament(GLContext& ctx, const GLArgmaxParams& params, size_t slices,
                               std::vector<std::pair<int64_t, int64_t>> steps, size_t outputs, size_t level);
// Row (n - r) mod n of W slot w: round r's bit (1: the later won).
std::pair<GLSliceCiphertext, double> gl_private_tournament(GLContext& ctx, std::vector<GLSliceCiphertext> scores,
                                                           const GLArgmax& t, const GLArgmaxObserver& observe = {},
                                                           std::optional<GLSliceCiphertext>* refreshed = nullptr);

#endif  // GL_AI_ARGMAX_HPP
