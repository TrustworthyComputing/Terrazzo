#include "gl/ai/gl_ai_model.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>

namespace {

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error("gl_ai_model: " + message); }

void read_exact(std::ifstream& in, void* out, size_t bytes, const std::string& what) {
    if (bytes > size_t(std::numeric_limits<std::streamsize>::max()) ||
        !in.read(static_cast<char*>(out), std::streamsize(bytes)))
        fail("failed to read " + what);
}

struct Entry {
    std::string dtype;
    std::vector<size_t> shape;
    size_t begin = 0, end = 0;
};

std::map<std::string, Entry> read_header(std::ifstream& in, const std::filesystem::path& path, size_t& data_start) {
    if (!in) fail("failed to open " + path.string());
    uint64_t size = 0;
    read_exact(in, &size, sizeof(size), "the safetensors header size");
    if (size > 16u << 20) fail("invalid safetensors header size in " + path.string());
    std::string text(size, '\0');
    read_exact(in, text.data(), size, "the safetensors header");
    data_start = sizeof(size) + size;
    const size_t file_size = std::filesystem::file_size(path);
    std::map<std::string, Entry> entries;
    const nlohmann::json header = nlohmann::json::parse(text);
    for (const auto& [name, value] : header.items()) {
        if (name == "__metadata__") continue;
        const auto offsets = value.at("data_offsets").get<std::array<size_t, 2>>();
        Entry e{value.at("dtype").get<std::string>(), value.at("shape").get<std::vector<size_t>>(), offsets[0],
                offsets[1]};
        size_t count = 1;
        for (const size_t d : e.shape) count *= d;
        const size_t width = e.dtype == "BF16" ? 2 : e.dtype == "F32" ? 4 : 0;
        if (!width || e.end < e.begin || e.end - e.begin != count * width || data_start + e.end > file_size)
            fail("unsupported dtype or invalid offsets for tensor " + name + " in " + path.string());
        entries.emplace(name, std::move(e));
    }
    return entries;
}

// BF16: the high half of the float's bits.
void read_values(std::ifstream& in, const Entry& e, size_t at, size_t count, float* out, const std::string& what) {
    in.seekg(std::streamoff(at));
    if (e.dtype == "F32") return read_exact(in, out, count * sizeof(float), what);
    MyVector<uint16_t> raw(count);
    read_exact(in, raw.data(), count * sizeof(uint16_t), what);
#pragma omp parallel for
    for (size_t i = 0; i < count; ++i) out[i] = std::bit_cast<float>(uint32_t(raw[i]) << 16);
}

MyVector<double> to_double(std::span<const float> values, bool fp16) {
    MyVector<double> v(values.size());
#pragma omp parallel for
    for (size_t i = 0; i < v.size(); ++i) v[i] = fp16 ? gl_fp16(values[i]) : double(values[i]);
    return v;
}

}  // namespace

GLTensors gl_load_safetensors(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    size_t start = 0;
    const auto entries = read_header(in, path, start);
    std::vector<std::pair<std::string, Entry>> order(entries.begin(), entries.end());
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.second.begin < b.second.begin; });
    GLTensors tensors;
    for (const auto& [name, e] : order) {
        MyVector<float>& t = tensors[name] = MyVector<float>((e.end - e.begin) / (e.dtype == "F32" ? 4 : 2));
        read_values(in, e, start + e.begin, t.size(), t.data(), "tensor " + name);
    }
    return tensors;
}

MyVector<double> gl_tensor_values(const GLTensors& tensors, const std::string& name, bool fp16) {
    const auto it = tensors.find(name);
    if (it == tensors.end()) fail("missing tensor " + name);
    return to_double(it->second, fp16);
}

nlohmann::json gl_read_json(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in.good()) fail("cannot read " + path.string());
    return nlohmann::json::parse(in);
}

void gl_rotate_rows(std::span<double> rows, size_t width, std::span<const double> signs, bool inverse) {
    if (!std::has_single_bit(width) || signs.size() != width || rows.size() % width)
        fail("a rotation needs power-of-two rows and one sign per column");
    const double norm = 1.0 / std::sqrt(static_cast<double>(width));
#pragma omp parallel for
    for (size_t r = 0; r < rows.size() / width; ++r) {
        double* v = rows.data() + r * width;
        if (!inverse)
            for (size_t i = 0; i < width; ++i) v[i] *= signs[i];
        for (size_t h = 1; h < width; h *= 2)
            for (size_t i = 0; i < width; i += 2 * h)
                for (size_t j = i; j < i + h; ++j) {
                    const double a = v[j], b = v[j + h];
                    v[j] = a + b;
                    v[j + h] = a - b;
                }
        for (size_t i = 0; i < width; ++i) v[i] *= norm * (inverse ? signs[i] : 1.0);
    }
}
