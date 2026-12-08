#include "gl/parameters/gl_device_parameter_generation.hpp"
#include "operations/bootstrap/gl_device_evalmod_bootstrap_api.hpp"
#include "operations/bootstrap/gl_device_bootstrap_transforms.hpp"
#include "operations/bootstrap/gl_device_w_bsgs.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "runtime/cuda_check.cuh"
#include "gl/context/gl_context.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace cuda_gl {
namespace {

// cos(2 pi x) on [-radius, radius] at the Chebyshev nodes; the evaluator applies the -1/4 shift and the 2^double_angle
// division.
GLMod1Parameters mod1_parameters(const GLHostContext& context, size_t level_q, size_t log_scale, int K,
                                 size_t degree, size_t double_angle) {
    gl_device_require(K > 0 && degree != 0, "gl_mod1: invalid K or degree");
    gl_device_require(level_q <= context.params.getMaxLevel(), "gl_mod1: LevelQ exceeds parameter chain");
    const double interval_shrink = std::ldexp(1.0, static_cast<int>(double_angle));
    const double radius = static_cast<double>(K) / interval_shrink;
    const uint64_t q0 = context.params.getModuli()[0];
    const double q_diff = static_cast<double>(q0) / std::exp2(std::round(std::log2(static_cast<double>(q0))));
    constexpr double inverse_two_pi = 0.15915494309189533577;
    const double sqrt2pi = std::pow(inverse_two_pi * q_diff, 1.0 / interval_shrink);
    const size_t count = degree + 1;
    std::vector<double> samples(count), chebyshev(count);
    for (size_t j = 0; j < count; ++j) {
        const double theta = std::numbers::pi * (static_cast<double>(j) + 0.5) / static_cast<double>(count);
        samples[j] = std::cos(2 * std::numbers::pi * (radius * std::cos(theta)));
    }
    for (size_t k = 0; k < count; ++k) {
        double sum = 0.0;
        for (size_t j = 0; j < count; ++j) {
            const double theta = std::numbers::pi * (static_cast<double>(j) + 0.5) / static_cast<double>(count);
            sum += samples[j] * std::cos(static_cast<double>(k) * theta);
        }
        chebyshev[k] = 2.0 * sum / static_cast<double>(count);
    }
    chebyshev[0] *= 0.5;
    for (size_t i = 0; i < count; ++i) chebyshev[i] = i % 2 ? 0.0 : chebyshev[i] * sqrt2pi;
    return GLMod1Parameters{
        .level_q = level_q,
        .log_scale = log_scale,
        .double_angle = double_angle,
        .q_diff = q_diff,
        .sqrt2pi = sqrt2pi,
        .cosine_offset = -0.25 / K,
        .chebyshev = std::move(chebyshev),
    };
}

GLBootstrapTransform make_stc_transform(GLDeviceContext& ctx, size_t level, size_t units) {
    const size_t lift = ctx.params().getSproutBits(level) != 0;
    level += lift;
    // Giant tiles of 4: the StC keyswitches are small, so wider tiles amortize their launches.
    GLBootstrapTransform m{.level = level, .y_extent = 4};

    const size_t stc_bits = ctx.desc().bootstrap_shape.stc_bits;
    m.w_scale = std::ldexp(1.0L, static_cast<int>((stc_bits + 1) / 2));
    const long double x_scale = std::ldexp(1.0L, static_cast<int>(stc_bits / 2));
    m.drop_count = units + lift;
    m.w_scalar_diagonals = gl_device_build_w_scalar_diagonals(
        ctx, level, m.w_scale, /*forward=*/true);
    if (ctx.params().slice_x_p_count) m.slice_x = gl_device_make_slice_x(ctx, false, level, x_scale, 1);
    const GLEncoding& x_pt =
        ctx.host().get_stc_x_forward_left_plaintext_evalw(
            level, x_scale);
    m.x_op = gl_device_matmul_operator_from_polys(ctx, x_pt, level, x_scale);
    return m;
}

GLBootstrapTransform make_cts_transform(GLDeviceContext& ctx, size_t level, long double transform_scale,
                                        long double w_scale, size_t w_drop_count) {
    GLBootstrapTransform m{.level = level, .drop_count = w_drop_count, .y_extent = size_t(gl_device_small_l2() ? 4 : 2), .w_scale = w_scale};

    m.cts_x = gl_device_make_cts_x_operator(ctx, level, transform_scale);
    if (ctx.params().slice_x_p_count) {
        long double sx = 1;
        for (size_t j = 0; j < ctx.params().slice_x_p_count; ++j)
            sx *= ctx.p_moduli()[ctx.params().cts_aks_p_count + j];
        m.slice_x = gl_device_make_slice_x(ctx, true, level, sx, transform_scale);
        m.slice_w = gl_device_build_w_scalar_diagonals(ctx, level, w_scale, false, true);
    }
    m.w_scalar_diagonals = gl_device_build_w_scalar_diagonals(ctx, level, w_scale, /*forward=*/false);
    return m;
}

GLBootstrapMaterial make_material(GLDeviceContext& ctx, const GLBootstrapLayout& desc) {
    const GLBootstrapShape& shape = ctx.desc().bootstrap_shape;
    GLBootstrapMaterial m{.layout = desc};
    const auto logical_of = [&](size_t physical) {
        for (size_t l = 0; l < desc.level_q_counts.size(); ++l)
            if (desc.level_q_counts[l] == physical + 1) return l;
        throw std::logic_error("EvalMod: a bootstrap boundary is not a level");
    };
    // Mod1 leaves 2^log_mod1_scale, so its output scaling absorbs the ratio to the output level's table scale.
    const size_t output = desc.landing_level ? desc.landing_level : desc.circuit_output_level;
    m.output_scale = gl_device_scale_table(ctx.desc(), desc.q_moduli, desc.level_q_counts, desc.level_sprout_bits,
                                           logical_of(desc.stc_input_level)).scales[logical_of(output)];
    if (desc.landing_level) m.landing_sprout_bits = desc.level_sprout_bits[logical_of(desc.landing_level)];
    const long double natural = std::ldexp(1.0L, static_cast<int>(desc.log_mod1_scale)) * (desc.landing_level
        ? std::ldexp(1.0L, m.landing_sprout_bits) / static_cast<long double>(ctx.q_moduli().at(desc.circuit_output_level))
        : 1.0L);
    m.real_output_bound = static_cast<double>(m.output_scale / natural);
    m.target_level = ctx.max_level();
    m.mod1_plan = gl_device_make_mod1_rescale_plan(
        ctx, desc.level_q_counts, desc.level_sprout_bits, desc.log_mod1_scale);
    m.mod1_plan.moddown_before_drop_level = desc.circuit_output_level;
    const auto& physical_top = m.mod1_plan.physical_level_by_logical;
    const size_t mod1_input_physical =
        physical_top.at(desc.mod1_input_level);
    const size_t cts_units = desc.level_q_counts.back() -
        desc.level_q_counts[desc.level_q_counts.size() - 2];
    gl_device_require(desc.log_mod1_scale < 63 && shape.log_message_ratio < 63,
            "EvalMod scale exponent out of range");
    m.message_ratio = std::ldexp(1.0L, static_cast<int>(shape.log_message_ratio));
    m.mod1_scale = std::ldexp(1.0L, static_cast<int>(desc.log_mod1_scale));

    m.mod1 = mod1_parameters(ctx.host(), desc.mod1_input_level, desc.log_mod1_scale, shape.mod1_k, shape.mod1_degree,
                             shape.mod1_double_angle);
    const auto circuit_output = std::find(
        physical_top.begin(), physical_top.end(), desc.circuit_output_level);
    const size_t circuit_output_logical =
        static_cast<size_t>(circuit_output - physical_top.begin());
    gl_device_require(shape.mod1_depth() ==
                desc.mod1_input_level - circuit_output_logical,
            "EvalMod Mod1 depth does not land at circuit output level");
    if (!ctx.chain_output_level())
        m.stc = make_stc_transform(ctx, desc.stc_input_level, desc.level_q_counts[1] - desc.level_q_counts[0]);

    (void)gl_device_mod1_tile_workspace_bytes(ctx, mod1_input_physical, m.mod1_plan);

    const long double q_entry = static_cast<long double>(ctx.entry_modulus());
    m.q_entry = q_entry;
    // ModRaise needs no integer scale-up: CtS-X absorbs the whole bridge gap.
    const long double bridge_gap = m.mod1_scale / q_entry;
    long double transform_scale =
        bridge_gap / static_cast<long double>(shape.mod1_k) / 2.0L;

    long double w_scale = 1.0L;
    for (size_t u = 0; u < cts_units; ++u) {
        w_scale *= static_cast<long double>(
            ctx.q_moduli()[m.target_level - u]);
    }
    gl_device_require(std::isfinite(w_scale) && w_scale > 0.0L &&
                w_scale < std::ldexp(1.0L, 62),
            "EvalMod: CtS plaintext scale exceeds int64 encoding");

    m.cts = make_cts_transform(ctx, m.target_level, transform_scale, w_scale, cts_units);
    GL_CUDA_CHECK(cudaDeviceSynchronize());
    return m;
}

}  // namespace

GLBootstrapMaterial& gl_device_bootstrap_material(GLDeviceContext& ctx) {
    auto& slot = ctx.bootstrap_cache_slot();
    if (slot) return *static_cast<GLBootstrapMaterial*>(slot.get());
    ctx.require_preparing("bootstrap material");
    auto layout = gl_device_bts16_layout_of(ctx.desc());
    if (ctx.chain_output_level())
        layout = gl_device_bts16_layout_at(std::move(layout), ctx.chain_output_level(), ctx.q_moduli());
    slot = std::make_shared<GLBootstrapMaterial>(
        make_material(ctx, layout));
    return *static_cast<GLBootstrapMaterial*>(slot.get());
}

}  // namespace cuda_gl
