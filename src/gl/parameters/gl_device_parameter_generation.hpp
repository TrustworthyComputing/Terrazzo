#ifndef GL_DEVICE_PARAMETER_GENERATION_HPP
#define GL_DEVICE_PARAMETER_GENERATION_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "gl/parameters/gl_sprout_capacity.hpp"
#include "gl/parameters/gl_params.hpp"

// GPU primes: transform primes in (2^28, 2^31).
inline constexpr uint64_t kGlDevicePrimeLowExclusive = uint64_t{1} << 20;
inline constexpr uint64_t kGlDevicePrimeHighInclusive = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());

inline bool gl_device_ring_supported(size_t n, size_t p) {
    return (n == 128 && p == 257) || (n == 256 && p == 127);
}
inline bool gl_device_w_bsgs_baby_supported(size_t phi, size_t baby) {
    return phi == 126 ? baby == 21 : baby == 32 || baby == 64;
}
// Device 0's L2 is below 64 MB (keys stream from DRAM).
bool gl_device_small_l2();
inline size_t gl_device_w_bsgs_baby(size_t phi) { return phi == 126 ? 21 : gl_device_small_l2() ? 64 : 32; }

// Each level's leading P primes (the widest digit plus headroom, trimmed to the 128-bit bound), and the bound itself
// for the largest key.
void gl_plan_keyswitch_p(GLParamsConfig& config, double headroom);
void gl_check_security(const GLParamsConfig& config);

namespace cuda_gl {

// The keyswitch kernels' bounds: primes one rescale drops, gadget digits, P primes, Q + P + shadow limbs.
inline constexpr size_t kGlDeviceMaxDrops = 2, kGlDeviceMaxDigits = 6, kGlDeviceMaxP = 32, kGlDeviceMaxQp = 68;

inline constexpr size_t kGlBts16ApplicationFloorLogicalLevel = 1;
struct GLBootstrapLayout {
    size_t mult_levels = 0;
    size_t log_scale = 0;
    size_t log_mod1_scale = 0;
    size_t stc_input_level = 0;  // physical
    size_t circuit_output_level = 0;  // physical
    size_t landing_level = 0;  // physical (0: none)
    size_t mod1_input_level = 0;  // logical

    std::vector<size_t> level_q_counts;
    std::vector<uint8_t> level_sprout_bits;
    std::vector<uint64_t> q_moduli;
    std::vector<uint64_t> p_moduli;
};

// round(scalar prescale ct / (Q_dropped 2^shift)) onto the target; a negative shift grows the sprout.
struct GLRescaleStep {
    size_t target_level;
    uint8_t target_sprout_bits = 0;
    uint64_t prescale = 1;
    // A plain tile product's ModDown runs before the drop, which then divides its rounding too.
    bool moddown_before_drop = false;
};

struct GLRescalePlan {
    size_t log_scale_bits = 0;
    std::vector<size_t> physical_level_by_logical;
    std::vector<uint64_t> prescales;
    std::vector<uint8_t> sprout_bits_by_logical_level;
    std::vector<long double> divisors;
    std::vector<long double> scales;
    // ModDown before the drop at this level (a bootstrap's output).
    size_t moddown_before_drop_level = SIZE_MAX;

    size_t drops(size_t l) const { return physical_level_by_logical[l] - physical_level_by_logical[l - 1]; }
    // The rescale from logical level l onto l - 1.
    GLRescaleStep step(size_t l) const {
        return {physical_level_by_logical.at(l - 1), sprout_bits_by_logical_level.at(l - 1), prescales.at(l),
                physical_level_by_logical[l - 1] == moddown_before_drop_level};
    }
    size_t logical_depth() const { return physical_level_by_logical.empty() ? 0 : physical_level_by_logical.size() - 1; }
    size_t input_physical_level() const { return physical_level_by_logical.empty() ? 0 : physical_level_by_logical.back(); }
    size_t output_physical_level() const { return physical_level_by_logical.empty() ? 0 : physical_level_by_logical.front(); }
};

// scale_l = sqrt(scale_{l-1} divisor_l), anchored at 2^log_scale.
GLRescalePlan gl_device_scale_table(const GLParamsConfig& params, const std::vector<uint64_t>& q_moduli,
                                    const std::vector<size_t>& q_count_by_logical,
                                    const std::vector<uint8_t>& sprout_bits_by_logical, size_t anchor);


GLBootstrapLayout gl_device_bts16_layout_of(const GLParamsConfig& params);
GLBootstrapLayout gl_device_bts16_layout_at(GLBootstrapLayout layout, size_t output_level,
                                            std::vector<uint64_t> q_moduli);

GLRescalePlan gl_device_make_mod1_rescale_plan(const std::vector<uint64_t>& q_moduli,
                                               const std::vector<size_t>& q_count_by_logical,
                                               const std::vector<uint8_t>& sprout_bits_by_logical, size_t log_scale_bits);
template <class Context>
GLRescalePlan gl_device_make_mod1_rescale_plan(const Context& ctx, const std::vector<size_t>& q_count_by_logical,
                                               const std::vector<uint8_t>& sprout_bits_by_logical, size_t log_scale_bits) {
    return gl_device_make_mod1_rescale_plan(ctx.q_moduli(), q_count_by_logical, sprout_bits_by_logical, log_scale_bits);
}

}  // namespace cuda_gl

#endif  // GL_DEVICE_PARAMETER_GENERATION_HPP
