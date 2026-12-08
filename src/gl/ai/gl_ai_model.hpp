#ifndef GL_AI_MODEL_HPP
#define GL_AI_MODEL_HPP

#include "gl/ai/gl_ai_argmax.hpp"
#include "gl/ai/gl_ai_attention.hpp"
#include "gl/ai/gl_ai_feed_forward.hpp"
#include "gl/ai/gl_ai_layernorm.hpp"
#include "gl/ai/gl_ai_linear.hpp"

#include <nlohmann/json_fwd.hpp>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// (out x in) row-major; query head h reads key/value head h / (heads / kv_heads).
struct GLLayerWeights {
    size_t hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, intermediate = 0;
    double epsilon = 0.0, rope_theta = 0.0;
    MyVector<double> wq, wk, wv, wo, w_gate, w_up, w_down;
    MyVector<double> bq, bk, bv, bo, b_up, b_down;
    MyVector<double> norm1, norm2, norm1_bias, norm2_bias;
};

struct GLLayerCalibration {
    GLLayerNorm norm1, norm2;
    double bound1 = 0.0, bound2 = 0.0;
    std::vector<GLSoftmax> softmax;
    double fill = 0.0;
    GLPolynomial activation;
    std::vector<double> signs1, signs2;
    GLSoftmax decode_softmax;
    double decode_context = 0.0;
};

struct GLLevels {
    size_t top = 0, attention = 0, numerator = 0, ffn = 0, output = 0;
};

struct GLLayer {
    GLLevels levels;
    GLLayerNorm norm1, norm2;
    double bound1 = 0.0, bound2 = 0.0;
    GLAttention attention;
    GLFeedForward ffn;
    GLPairedScale attention_residual;
    GLPairedLinear ffn_residual;
    std::vector<GLMatrix> weights;
    std::optional<GLCiphertext> kv, generated_kv;
    struct {
        GLSliceLinear q, k, v, o, gate, up, down;
        std::optional<GLPlaintext> sink_key, sink_value;
        GLSoftmax softmax;
        double context = 0.0, fill = 0.0;
    } decode;
};

struct GLModel {
    std::vector<GLLayer> layers;
    GLOnes ones;
    size_t head_level = 0;
    GLFeedForward head;
    GLLayerNorm norm;
    double bound = 0.0;
    std::vector<GLPairedLinear> lm_head;
    std::optional<GLArgmax> prediction;
    std::optional<std::pair<GLPlaintext, GLPlaintext>> rope;
    struct {
        std::vector<GLSliceLinear> head, embedding;
        std::optional<std::pair<GLPlaintext, GLPlaintext>> rope;
        GLSliceProgram qkv, o, ffn, down, head_chunk, embedding_chunk;
        size_t row = 0;
        double rope_theta = 0.0;
    } generation;
};

// Rows times Q = diag(signs) H / sqrt(width) (inverse: Q^T), H the Walsh-Hadamard matrix.
void gl_rotate_rows(std::span<double> rows, size_t width, std::span<const double> signs, bool inverse);

using GLTensors = std::unordered_map<std::string, MyVector<float>>;
GLTensors gl_load_safetensors(const std::filesystem::path& path);
// fp16: each value rounded to binary16.
MyVector<double> gl_tensor_values(const GLTensors& tensors, const std::string& name, bool fp16 = false);
MyVector<double> gl_load_safetensors_rows(const std::filesystem::path& path, const std::string& name,
                                          std::span<const size_t> ids, bool fp16);
nlohmann::json gl_read_json(const std::filesystem::path& path);

#endif  // GL_AI_MODEL_HPP
