#ifndef CUDA_GL_DEVICE_EVALMOD_BOOTSTRAP_API_HPP
#define CUDA_GL_DEVICE_EVALMOD_BOOTSTRAP_API_HPP

#include <array>
#include <cstddef>
#include <memory>

#include "operations/bootstrap/gl_device_bootstrap_transforms.hpp"
#include "gl/parameters/gl_device_parameter_generation.hpp"
#include "operations/core/gl_device_api.hpp"

namespace cuda_gl {

struct GLBootstrapMaterial {
    GLBootstrapLayout layout;
    long double output_scale = 0;
    double real_output_bound = 0;
    uint8_t landing_sprout_bits = 0;
    size_t target_level = 0;
    long double message_ratio = 1, mod1_scale = 1, q_entry = 1;
    GLBootstrapTransform stc, cts;
    GLMod1Parameters mod1;
    GLRescalePlan mod1_plan;
};

GLBootstrapMaterial& gl_device_bootstrap_material(GLDeviceContext& ctx);

// An input in [-bound, bound]: xw an EvalXW xw message (slice: K = 1), else EvalXYW xyw; normalized returns m / bound.
struct GLEvalModRequest {
    double bound = 1.0;
    bool xw = false;
    bool slice = false;
    bool normalized = false;
    bool real = false;
    GLDeviceCiphertext* imag = nullptr;
    size_t output_level = 0;
};

// ScaleDown multiplies by round(q_entry / (scale ratio bound)); Mod1's output scaling takes the realized ratio, so the
// rounding is free.
void gl_device_evalmod_bootstrap(GLDeviceContext& ctx, GLDeviceCiphertext& ct, const GLEvalModRequest& request);

// Stages in ms: StC, ScaleDown, ModRaise with CtS-X, the rest of CtS, Mod1.
std::array<float, 5> gl_device_bootstrap_stage_ms();

}  // namespace cuda_gl

#endif
