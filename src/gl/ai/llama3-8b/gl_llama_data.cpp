#include "gl/ai/llama3-8b/gl_llama.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

// SiLU(x) - x/2 = x (sigma(x) - 1/2) (even).
double silu_even(double x) { return 0.5 * x * std::tanh(0.5 * x); }

GLSoftmax softmax(const std::array<double, 2>& scores, const nlohmann::json& intervals,
                  const std::vector<size_t>& root_degrees, size_t exp_degree) {
    const double shrink = std::ldexp(1.0, -static_cast<int>(root_degrees.size()));
    GLSoftmax s{.exponential = gl_minimax_fit([=](double x) { return std::exp(x * shrink); }, scores[0], scores[1],
                                              exp_degree + 1)};
    for (size_t r = 0; r < root_degrees.size(); ++r) {
        const auto v = intervals.at("norm" + std::to_string(r)).get<std::array<double, 2>>();
        s.inverse_root.push_back(gl_minimax_fit([](double x) { return 1.0 / std::sqrt(x); }, v[0], v[1],
                                                root_degrees[r] + 1, false, true));
    }
    return s;
}

}  // namespace

std::filesystem::path gl_llama_model_dir() {
    return std::filesystem::path(__FILE__).parent_path() / "data/meta-llama-3-8b";
}

GLLayerWeights gl_load_llama_layer(const std::filesystem::path& dir, size_t layer) {
    const auto config = gl_read_json(dir / "config.json");
    const GLTensors t = gl_load_safetensors(dir / ("layer" + std::to_string(layer) + ".safetensors"));
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    const auto at = [&](const std::string& name) { return gl_tensor_values(t, p + name, /*fp16=*/true); };
    const size_t hidden = config.at("hidden_size"), heads = config.at("num_attention_heads");
    GLLayerWeights w{.hidden = hidden,
                     .heads = heads,
                     .kv_heads = config.at("num_key_value_heads"),
                     .head_dim = hidden / heads,
                     .intermediate = config.at("intermediate_size"),
                     .epsilon = config.at("rms_norm_eps"),
                     .rope_theta = config.at("rope_theta")};
    w.wq = at("self_attn.q_proj.weight"), w.wk = at("self_attn.k_proj.weight");
    w.wv = at("self_attn.v_proj.weight"), w.wo = at("self_attn.o_proj.weight");
    w.w_gate = at("mlp.gate_proj.weight"), w.w_up = at("mlp.up_proj.weight"), w.w_down = at("mlp.down_proj.weight");
    w.norm1 = at("input_layernorm.weight"), w.norm2 = at("post_attention_layernorm.weight");
    return w;
}

GLLayerWeights gl_load_llama_head(const std::filesystem::path& dir) {
    const GLTensors t = gl_load_safetensors(dir / "head.safetensors");
    GLLayerWeights w{.norm1 = gl_tensor_values(t, "model.norm.weight", /*fp16=*/true)};
    w.hidden = w.norm1.size();
    w.w_up = gl_tensor_values(t, "lm_head.weight", /*fp16=*/true);
    return w;
}

MyVector<double> gl_load_llama_embeddings(const std::filesystem::path& dir) {
    return gl_tensor_values(gl_load_safetensors(dir / "embed_tokens.safetensors"), "model.embed_tokens.weight", true);
}

std::vector<GLLayerCalibration> gl_load_llama_calibration(const std::filesystem::path& dir, size_t count,
                                                          bool sanitize) {
    const auto config = gl_read_json(dir / "config.json"), j = gl_read_json(dir / "calibration.json");
    const size_t hidden = config.at("hidden_size");
    const double epsilon = config.at("rms_norm_eps");
    const auto signs1 = j.at("signs_r1").get<std::vector<double>>(), signs2 = j.at("signs_r2").get<std::vector<double>>();
    const auto& entries = j.at("layers");
    if (count > entries.size()) throw std::runtime_error("calibration.json covers fewer layers");
    std::vector<GLLayerCalibration> layers;
    for (size_t l = 0; l < count; ++l) {
        const auto& entry = entries.at(l);
        if (entry.at("layer") != l) throw std::runtime_error("calibration.json must list layers 0, 1, ... in order");
        const auto& iv = entry.at("intervals");
        const auto& degrees = entry.at("degrees");
        const auto interval = [&](const char* key) { return iv.at(key).get<std::array<double, 2>>(); };
        const auto rmsnorm = [&](const char* mean_square, const char* block) {
            const auto ms = interval(mean_square);
            return gl_rmsnorm_config(hidden, ms[0], ms[1], interval(block)[1], degrees.at("rmsnorm").get<size_t>(),
                                     epsilon, /*bootstrap_variance=*/true, kGlLlamaBlocks);
        };
        const auto gate = interval("gate");
        const double r = std::max(std::abs(gate[0]), std::abs(gate[1]));
        const size_t exp_degree = degrees.at("exp");
        GLLayerCalibration& c = layers.emplace_back(GLLayerCalibration{
            .norm1 = rmsnorm("ms1", "blk1_rot"),
            .norm2 = rmsnorm("ms2", "blk2_rot"),
            .bound1 = interval("x1n_rot")[1],
            .bound2 = interval("x2n_rot")[1],
            .fill = entry.at("fill"),
            .activation = gl_minimax_fit(silu_even, -r, r, degrees.at("silu").get<size_t>() + 1, /*even=*/true),
            .signs1 = signs1,
            .signs2 = signs2});
        c.softmax.push_back(softmax(interval("shifted"), iv, degrees.at("roots").get<std::vector<size_t>>(), exp_degree));
        const auto& d = entry.at("decode").at("intervals");
        c.decode_softmax = softmax(d.at("shifted").get<std::array<double, 2>>(), d,
                                   entry.at("decode").at("root_degrees").get<std::vector<size_t>>(), exp_degree);
        c.decode_context = d.at("ctx_rot").at(1).get<double>();
    }
    if (count < entries.size()) return layers;
    const auto& norm = j.at("final_norm");
    const auto ms = norm.at("intervals").at("ms").get<std::array<double, 2>>();
    GLLayerCalibration& head = layers.emplace_back(GLLayerCalibration{
        .norm1 = gl_rmsnorm_config(hidden, ms[0], ms[1], 0.0,
                                   ((norm.at("degrees").at("rmsnorm").get<size_t>() + 1) >> (sanitize ? 1 : 0)) - 1,
                                   epsilon, /*bootstrap_variance=*/false, kGlLlamaBlocks),
        .bound1 = norm.at("intervals").at("h_rot").at(1).get<double>()});
    head.norm1.newton = false;
    return layers;
}

GLParamsRequest gl_llama_params(std::span<const GLLayerCalibration> calibration, size_t layers, bool sanitize) {
    size_t depth = calibration.size() > layers ? gl_llama_head_level(calibration.back(), sanitize) : 0;
    for (size_t l = 0; l < layers; ++l) depth = std::max(depth, gl_llama_levels(calibration[l]).top);
    return {.mult_depth = depth, .log_scale = 38, .bootstrap = true};
}

GLLlamaFixture gl_load_llama_fixture(const std::filesystem::path& dir, size_t layer) {
    const auto path = dir / ("llama_test_layer" + std::to_string(layer) + "_wikitext2_16_fp32.bin");
    std::ifstream in(path, std::ios::binary);
    const auto require = [&](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string(what) + " " + path.string());
    };
    require(in.good(), "cannot open");
    const auto read = [&](auto& values, size_t count) {
        values.resize(count);
        in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(values[0])));
        require(in.good(), "truncated fixture");
    };
    std::vector<char> magic;
    std::vector<uint32_t> fields, starts;
    read(magic, 8);
    read(fields, 8);
    // Version 3 (layers after the first) omits the input, which is the previous layer's output.
    require(std::string(magic.data(), 8) == std::string("LLMBAT2", 8) && (fields[0] == 2 || fields[0] == 3) &&
                fields[1] == layer, "invalid fixture header in");
    GLLlamaFixture f{.batch = fields[2], .tokens = fields[3]};
    const size_t values = f.batch * f.tokens * fields[4];
    read(starts, f.batch);
    read(f.token_ids, f.batch * f.tokens);
    read(f.prefix, size_t(fields[5]) * fields[4]);
    if (fields[0] == 2) read(f.input, values);
    for (auto* v : {&f.context, &f.attention_residual, &f.output}) read(*v, values);
    require(in.peek() == std::ifstream::traits_type::eof(), "trailing bytes in");
    return f;
}
