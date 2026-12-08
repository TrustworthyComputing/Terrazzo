#ifndef GL_AI_BERT_GL_BERT_HPP
#define GL_AI_BERT_GL_BERT_HPP

// BERT layers over packed xw tiles (tokens on X, examples on W); each LayerNorm affine folds into the next projections.

#include "gl/ai/gl_ai_model.hpp"

#include <array>
#include <filesystem>

std::filesystem::path gl_bert_model_dir(bool large = false);
std::vector<GLLayerWeights> gl_load_bert_weights(const std::filesystem::path& dir);
std::vector<GLLayerCalibration> gl_load_bert_calibration(const std::filesystem::path& dir);

inline GLParamsRequest gl_bert_params(size_t log_scale = 35) {
    return {.mult_depth = 15, .log_scale = log_scale, .bootstrap = true};
}
GLLevels gl_bert_levels(size_t application_top, const GLLayerCalibration& calibration);
GLRequirements gl_bert_requirements(size_t application_top, std::span<const GLLayerCalibration> layers);

GLLayer gl_prepare_bert_layer(GLContext& ctx, GLOnes& ones, const GLLayerWeights& weights,
                              const GLLayerCalibration& calibration, const GLLevels& levels,
                              std::span<const double> input_gamma, std::span<const double> input_beta,
                              std::span<const size_t> valid);
std::vector<GLCiphertext> gl_bert_layer(GLContext& ctx, std::vector<GLCiphertext> input, const GLLayer& layer,
                                        const GLObserver& observe = {});

// Prepares everything inference reads, so a run makes no host transfers.
GLRequirements gl_bert_model_requirements(size_t application_top, std::span<const GLLayerWeights> weights,
                                          std::span<const GLLayerCalibration> calibration, bool sanitize);
GLModel gl_prepare_bert_model(GLContext& ctx, std::span<const GLLayerWeights> weights,
                              std::span<const GLLayerCalibration> calibration, std::span<const size_t> valid,
                              bool sanitize);
GLCiphertext gl_bert_infer(GLContext& ctx, std::vector<GLCiphertext> input, const GLModel& model,
                           const GLObserver& observe = {});
std::pair<GLSliceCiphertext, double> gl_bert_predict(GLContext& ctx, const GLCiphertext& logits, const GLModel& model,
                                                     const GLArgmaxObserver& observe = {});

// The 256-input SST-2 test cohort, values [input][token][feature].
struct GLBertFixture {
    static constexpr size_t batch = 256, tokens = 128, classes = 2;
    std::vector<uint32_t> labels, predictions;
    std::vector<size_t> valid;
    std::vector<float> logits;
    std::array<std::vector<float>, 4> checkpoints;
    std::vector<std::vector<float>> boundaries;
};
GLBertFixture gl_load_bert_fixture(const std::filesystem::path& dir, size_t layer, const std::string& name = {});

#endif  // GL_AI_BERT_GL_BERT_HPP
