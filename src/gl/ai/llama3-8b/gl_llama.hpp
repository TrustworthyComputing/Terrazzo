#ifndef GL_AI_LLAMA_GL_LLAMA_HPP
#define GL_AI_LLAMA_GL_LLAMA_HPP

// Llama-3-8B layers on a head-batched W-blocked tile (two heads per block); the public [BOS] sink's key is shed from
// every key.

#include "gl/ai/gl_ai_model.hpp"

#include <filesystem>
#include <functional>

inline constexpr size_t kGlLlamaBlocks = 16, kGlLlamaBos = 128000, kGlLlamaEos = 128001;
inline constexpr double kGlLlamaLogitBound = 40.0, kGlLlamaResolution = 0.02;

std::filesystem::path gl_llama_model_dir();
GLLayerWeights gl_load_llama_layer(const std::filesystem::path& dir, size_t layer);
GLLayerWeights gl_load_llama_head(const std::filesystem::path& dir);
MyVector<double> gl_load_llama_embeddings(const std::filesystem::path& dir);
std::vector<GLLayerCalibration> gl_load_llama_calibration(const std::filesystem::path& dir, size_t count,
                                                          bool sanitize);

GLLevels gl_llama_levels(const GLLayerCalibration& calibration);
size_t gl_llama_head_level(const GLLayerCalibration& head, bool sanitize);
GLRequirements gl_llama_requirements(size_t application_top, const GLLayerWeights& weights,
                                     std::span<const GLLayerCalibration> layers, size_t phi,
                                     const GLLayerCalibration* head, bool sanitize, bool generation);

GLLayer gl_prepare_llama_layer(GLContext& ctx, const GLLayerWeights& weights, const GLLayerCalibration& calibration,
                               std::span<const double> prefix, bool generation);
// Weight streaming: each layer is staged and streamed into the previous layer's allocation before it runs.
void gl_llama_stage(GLContext& ctx, GLLayer& layer, bool release);
void gl_llama_stream_in(GLContext& ctx, GLLayer& next, GLLayer& previous, bool decode = false);
void gl_llama_drop_prompt_tables(GLLayer& layer);
void gl_llama_prefetch(GLContext& ctx, GLLayer& layer, bool kv = false);

void gl_prepare_llama_rope(GLContext& ctx, GLModel& model, const GLLayerWeights& weights);
void gl_prepare_llama_head(GLContext& ctx, GLModel& model, const GLLayerWeights& head,
                           const GLLayerCalibration& calibration, std::span<const double> signs1, bool sanitize,
                           std::span<const double> embeddings = {});

GLCiphertext gl_llama_layer(GLContext& ctx, GLCiphertext h, GLModel& model, size_t i, bool keep_kv,
                            const GLObserver& observe = {});
GLCiphertext gl_llama_final_norm(GLContext& ctx, GLCiphertext h, const GLModel& model);
// Each LM-head chunk streamed into the allocation before its logit tiles go to `tile`.
void gl_llama_lm_head(GLContext& ctx, const GLCiphertext& x, GLModel& model, GLPairedLinear& allocation,
                      const std::function<void(GLCiphertext)>& tile);

void gl_llama_last_row(GLContext& ctx, const GLCiphertext& tile, std::vector<GLSliceCiphertext>& scores,
                       const GLArgmax& next);
std::vector<size_t> gl_llama_token_ids(GLContext& ctx, const GLSliceCiphertext& bits, const GLArgmax& next);

void gl_llama_set_position(GLContext& ctx, GLModel& model, size_t row);
GLSliceCiphertext gl_llama_decode_layer(GLContext& ctx, GLSliceCiphertext h, GLModel& model, size_t i,
                                        const GLObserver& observe = {});
std::vector<GLSliceCiphertext> gl_llama_decode_scores(GLContext& ctx, GLSliceCiphertext h, GLModel& model,
                                                      GLSliceLinear& allocation);
GLSliceCiphertext gl_llama_decode_embed(GLContext& ctx, const GLSliceCiphertext& bits, GLModel& model,
                                        GLSliceLinear& allocation);

GLParamsRequest gl_llama_params(std::span<const GLLayerCalibration> calibration, size_t layers, bool sanitize);

struct GLLlamaFixture {
    size_t batch = 0, tokens = 0;
    std::vector<uint32_t> token_ids;
    std::vector<float> prefix, input, context, attention_residual, output;
};
GLLlamaFixture gl_load_llama_fixture(const std::filesystem::path& dir, size_t layer);

#endif  // GL_AI_LLAMA_GL_LLAMA_HPP
