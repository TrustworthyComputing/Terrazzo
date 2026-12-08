#include "gl/ai/bert/gl_bert.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <numbers>
#include <stdexcept>
#include <string>

namespace {

// GELU(x) - x / 2 (even).
double gelu_even(double x) { return 0.5 * x * std::erf(x / std::numbers::sqrt2); }

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("gl_bert_data: " + message);
}

}  // namespace

std::filesystem::path gl_bert_model_dir(bool large) {
    return std::filesystem::path(__FILE__).parent_path() /
           (large ? "../bert-large/data/bert-large-uncased-sst2/seed-42" : "data/bert-base-uncased-sst2/seed-42");
}

std::vector<GLLayerWeights> gl_load_bert_weights(const std::filesystem::path& dir) {
    const auto config = gl_read_json(dir / "config.json");
    const GLTensors t = gl_load_safetensors(dir / "model.safetensors");
    const auto at = [&](const std::string& name) { return gl_tensor_values(t, name); };
    const size_t layers = config.at("num_hidden_layers"), hidden = config.at("hidden_size");
    const size_t heads = config.at("num_attention_heads");
    std::vector<GLLayerWeights> w;
    for (size_t i = 0; i < layers; ++i) {
        const std::string p = "bert.encoder.layer." + std::to_string(i) + ".";
        GLLayerWeights& l = w.emplace_back(GLLayerWeights{.hidden = hidden,
                                                          .heads = heads,
                                                          .kv_heads = heads,
                                                          .head_dim = hidden / heads,
                                                          .intermediate = config.at("intermediate_size"),
                                                          .epsilon = config.at("layer_norm_eps")});
        l.wq = at(p + "attention.self.query.weight"), l.bq = at(p + "attention.self.query.bias");
        l.wk = at(p + "attention.self.key.weight"), l.bk = at(p + "attention.self.key.bias");
        l.wv = at(p + "attention.self.value.weight"), l.bv = at(p + "attention.self.value.bias");
        l.wo = at(p + "attention.output.dense.weight"), l.bo = at(p + "attention.output.dense.bias");
        l.norm1 = at(p + "attention.output.LayerNorm.gamma"), l.norm1_bias = at(p + "attention.output.LayerNorm.beta");
        l.w_up = at(p + "intermediate.dense.weight"), l.b_up = at(p + "intermediate.dense.bias");
        l.w_down = at(p + "output.dense.weight"), l.b_down = at(p + "output.dense.bias");
        l.norm2 = at(p + "output.LayerNorm.gamma"), l.norm2_bias = at(p + "output.LayerNorm.beta");
    }
    GLLayerWeights& head = w.emplace_back(GLLayerWeights{.hidden = hidden});
    head.w_up = at("bert.pooler.dense.weight"), head.b_up = at("bert.pooler.dense.bias");
    head.w_down = at("classifier.weight"), head.b_down = at("classifier.bias");
    return w;
}

std::vector<GLLayerCalibration> gl_load_bert_calibration(const std::filesystem::path& dir) {
    const auto config = gl_read_json(dir / "config.json");
    const auto file = gl_read_json(dir / "calibration.json");
    const size_t layers = config.at("num_hidden_layers"), hidden = config.at("hidden_size");
    const double epsilon = config.at("layer_norm_eps");
    require(file.at("population") == "all_token_rows" && file.at("hidden_size") == hidden &&
                file.at("layers").size() == layers,
            "calibration.json must cover all token rows of every layer of this model");
    const auto& margins = file.at("margins").at("layernorm");
    const double low = margins.at("low"), high = margins.at("high");
    const auto degree = [](const nlohmann::json& j, const char* key) { return j.at(key).get<size_t>(); };
    std::vector<GLLayerCalibration> cal;
    for (size_t i = 0; i < layers; ++i) {
        const auto& layer = file.at("layers").at(i);
        GLLayerCalibration& c = cal.emplace_back();
        const auto& s = layer.at("softmax");
        const auto window = s.at("score_interval").get<std::array<double, 2>>();
        const double shift = s.at("shift"), divisor = std::exp2(s.at("rounds").get<double>());
        GLPolynomial exponential = gl_chebyshev_fit([&](double x) { return std::exp((x - shift) / divisor); },
                                                    window[0], window[1], degree(s, "exponential_fit_degree") + 1);
        exponential.chebyshev.resize(degree(s, "exponential_degree") + 1);
        require(s.at("norm_intervals").size() == degree(s, "rounds"), "one softmax norm interval per round");
        std::vector<GLPolynomial> roots;
        for (const auto& round : s.at("norm_intervals")) {
            const auto v = round.at("certified").get<std::array<double, 2>>();
            require(v[0] > 0.0 && v[1] > v[0] && std::isfinite(v[1]), "invalid inverse-root interval");
            roots.push_back(gl_chebyshev_fit([](double x) { return 1.0 / std::sqrt(x); }, v[0], v[1],
                                             degree(s, "inverse_root_degree") + 1));
        }
        for (const double gain : s.at("head_exponential_gains")) {
            require(std::isfinite(gain) && gain > 0.0, "invalid head exponential gain");
            GLSoftmax& head = c.softmax.emplace_back(GLSoftmax{.exponential = exponential, .inverse_root = roots});
            for (double& v : head.exponential.chebyshev) v *= gain;
        }
        c.fill = window[0] + 0.5;
        const auto& norm = layer.at("layernorm");
        for (const auto& [site, out] : {std::pair{"attention", &c.norm1}, std::pair{"output", &c.norm2}}) {
            const auto v = norm.at(site).get<std::array<double, 2>>();
            *out = gl_layernorm_config(hidden, low * v[0], high * v[1], degree(norm, "degree"), epsilon);
        }
        c.bound1 = c.bound2 = std::exp2(std::ceil(0.5 * std::log2(static_cast<double>(hidden))));
        const auto& g = layer.at("gelu");
        const double r = g.at("radius");
        c.activation = gl_minimax_fit(gelu_even, -r, r, degree(g, "degree") + 1, /*even=*/true);
    }
    const auto& pooler = file.at("pooler");
    const double bound = pooler.at("bound");
    cal.emplace_back().activation =
        gl_chebyshev_fit([](double x) { return std::tanh(x); }, -bound, bound, degree(pooler, "degree") + 1);
    return cal;
}

GLBertFixture gl_load_bert_fixture(const std::filesystem::path& dir, size_t layer, const std::string& name) {
    constexpr size_t B = GLBertFixture::batch, T = GLBertFixture::tokens, C = GLBertFixture::classes;
    const auto path = dir / (name.empty() ? "bert_test_layer" + std::to_string(layer) + "_sst2_256_seed42_fp32.bin" : name);
    std::ifstream input(path, std::ios::binary);
    require(input.good(), "cannot open the batch fixture " + path.string());
    const auto read = [&](auto& values, size_t count, bool keep = true) {
        if (keep) {
            values.resize(count);
            input.read(reinterpret_cast<char*>(values.data()), std::streamsize(count * sizeof(values[0])));
        } else {
            input.seekg(std::streamoff(count * sizeof(values[0])), std::ios::cur);
        }
        require(input.good(), "truncated batch fixture " + path.string());
    };
    std::vector<char> magic;
    std::vector<uint32_t> fields, indices;
    read(magic, 8);
    read(fields, 9);
    // Version 3 (a test-split part) holds only the input and the logits.
    const bool part = fields[0] == 3;
    require(std::string(magic.data(), 8) == std::string("BRTBAT1", 8) && fields[0] >= 1 && fields[0] <= 3 &&
                fields[1] == layer && (fields[2] > 0 || part) && fields[3] == B && fields[4] == T && fields[5] > 0 &&
                fields[5] <= T && fields[6] > 0 && fields[7] == C && fields[8] == 42,
            "the batch fixture's header does not match the layer");
    const size_t hidden = fields[6];
    GLBertFixture f;
    std::vector<uint8_t> mask;
    std::vector<float> skipped;
    read(indices, B), read(f.labels, B), read(f.predictions, B), read(mask, B * T);
    if (!part) {
        read(skipped, B * T * T, false);
        for (auto& values : f.checkpoints) read(values, B * T * hidden);
    }
    f.boundaries.resize(fields[2] + 1);
    for (auto& values : f.boundaries) read(values, B * T * hidden);
    read(f.logits, B * C);
    if (fields[0] == 2) read(skipped, 2 * B * hidden, false);
    require(input.tellg() == std::streamoff(std::filesystem::file_size(path)), "trailing bytes in the batch fixture");
    std::vector<bool> seen(1821);
    size_t most = 0;
    for (size_t s = 0; s < B; ++s) {
        require(f.labels[s] <= C && f.predictions[s] < C, "the batch has an invalid class");
        require(indices[s] < seen.size() && (f.labels[s] == C || !seen[indices[s]]),
                "the batch needs distinct SST-2 inputs");
        seen[indices[s]] = true;
        const auto row = mask.begin() + std::ptrdiff_t(s * T);
        const size_t valid = size_t(std::find(row, row + T, 0) - row);
        require(valid > 0 && std::all_of(row, row + valid, [](uint8_t m) { return m == 1; }) &&
                    std::all_of(row + std::ptrdiff_t(valid), row + T, [](uint8_t m) { return m == 0; }),
                "the batch's masks must be nonempty prefixes");
        f.valid.push_back(valid);
        most = std::max(most, valid);
    }
    require(most == fields[5], "the batch fixture's most valid tokens are stale");
    return f;
}
