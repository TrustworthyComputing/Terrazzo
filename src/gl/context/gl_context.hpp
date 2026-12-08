#ifndef GL_CONTEXT_HPP
#define GL_CONTEXT_HPP

#include "gl/ciphertext/gl_ciphertext.hpp"
#include "gl/context/gl_context_types.hpp"
#include "gl/context/gl_key_seed.hpp"
#include "math/ntt.hpp"
#include "gl/parameters/gl_params.hpp"
#include "math/fft.hpp"
#include "util/throw_if.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>

inline int64_t gl_positive_mod(int64_t value, size_t modulus) {
    if (modulus == 0) {
        throw std::invalid_argument("gl_positive_mod: modulus must be positive");
    }
    const int64_t m = static_cast<int64_t>(modulus);
    const int64_t r = value % m;
    return r < 0 ? r + m : r;
}

struct GLFFTPlan {
    size_t length;
    MyVector<size_t> bit_reverse;
    MyVector<Complex> twiddle_fft;
    MyVector<Complex> twiddle_ifft;
};

struct GLSplitSecretKeyEval {
    MyVector<uint32_t> u, v, u_shoup = {}, v_shoup = {};
};

// sigma(s) at slot (half h, x, w) reads s at (h ^ swap, x[h][x], w[w]) on every limb.
struct GLSlotMap {
    std::array<MyVector<uint32_t>, 2> x;
    MyVector<uint32_t> w;
    bool swap = false;
};

struct GLSmallKeyFamily {
    MyVector<GLHybridSwitchKeyPart> w32;
    MyVector<GLSproutKeyPart> sprout;
};

struct GLBasis {
    MyVector<GLSplitModulusInfo> splits;
    MyVector<GLNTTPlan> plans;
};

struct GLBases {
    GLBasis q, p, sprout;
};

struct GLSecretEvals {
    MyVector<GLSplitSecretKeyEval> q, p, sprout;
};

struct GLSecrets {
    GLSecretEvals dense, sparse;
};

struct GLRotationTables {
    // Galois diagonal k (Y -> X^(1 + 4k)) meets X slot x at Y slot diagonal_y_slots[(half * n + k) * n + x].
    MyVector<uint16_t> diagonal_y_slots;
    // By key code: -1 conjugation, x X rotation, n w W rotation.
    std::map<int64_t, GLSlotMap> sigma;
};

struct GLEvalKeys {
    // By (code, P count), code -2 relinearization; each at the highest level at most the cap using that P count.
    std::map<std::pair<int64_t, size_t>, GLSmallKeyFamily> small;
    MyVector<GLHybridSwitchKeyPart> dense_to_sparse;
    MyVector<GLHybridSwitchKeyPart3D> syinv, sx_syinv, stc_transpose, cts_aks;
};

// The host side of a context; `keys` is cleared once the device holds them.
struct GLHostContext {
    explicit GLHostContext(GLParams&& params);
    explicit GLHostContext(const GLParamsConfig& config);

    const GLSmallKeyFamily& small_key(int64_t code, size_t p_count) const {
        const auto it = keys.small.find({code, p_count});
        if (it == keys.small.end())
            throw std::invalid_argument("gl_context: no key " + std::to_string(code) + " over " +
                                        std::to_string(p_count) + " P primes");
        return it->second;
    }
    const GLEncoding& get_stc_x_forward_left_plaintext_evalw(size_t level, long double scale) const;
    const GLEncoding& get_cts_x_inverse_left_plaintext_evalw(size_t level,
                                                              long double scale,
                                                              long double transform_scale) const;
    const GLEncoding& get_cts_x_inverse_left_plaintext_evalw_side(
        size_t side_count, long double scale, long double transform_scale) const;

    GLParams params;
    MyVector<size_t> perm_5powers_to_linear;
    GLFFTPlan gl_fft_plan;
    GLRaderFFTPlan gl_rader_fft_plan;
    GLSecrets secrets;
    GLBases bases;
    GLRotationTables rotations;
    GLEvalKeys keys;

private:
    enum class XPlaintextKind : uint8_t { StCForward, CtSInverse, CtSInverseSide };
    using XPlaintextKey = std::tuple<size_t, long double, long double>;
    const GLEncoding& cached_x_plaintext(XPlaintextKind kind, const XPlaintextKey& key,
                                         std::span<const GLSplitModulusInfo> splits) const;
    // Serializes the lazy plaintext caches; recursive, since a builder may consult another cache.
    mutable std::recursive_mutex lazy_cache_mutex;
    mutable std::map<XPlaintextKey, GLEncoding> x_plaintext_cache[4];
};

#endif  // GL_CONTEXT_HPP
