#include <cstddef>
#include <cstdint>

#include "math/crt/gl_shadow_crt.cuh"
#include "math/modular/smod.cuh"
#include "math/ntt/gl_ntt_device_tables.hpp"
#include "math/ntt/gl_ntt_x_slice.cuh"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "operations/keyswitch/gl_keyswitch_device.cuh"
#include "operations/keyswitch/gl_sprout_tail.cuh"
#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_require.hpp"

namespace cuda_gl {

namespace {
// Centered P residues let one conversion c (|c| <= kP/2) serve drops, survivors and sprout alike.
template <int N, int DROPS = 0, bool SHRINK = false>
__global__ __launch_bounds__(N, 768 / N)
void sprout_moddown_kernel(
    __grid_constant__ const GLSproutModDownArgs args,
    __grid_constant__ const GLModUpPlan p_plan,
    const GLLimbTables* __restrict__ limbs,
    size_t elems) {
    GL_GRID_DEPENDENCY_WAIT();
    const int drop_count = DROPS ? DROPS : args.drop_count;
    const bool has_shrink = DROPS ? SHRINK : args.shrink_bits != 0;
    const int shrink_bits = has_shrink ? args.shrink_bits : 0;
    const int comp = static_cast<int>(blockIdx.z);
    extern __shared__ int32_t shared[];
    const int total_targets = args.survivor_count + ((args.mask_new >> shrink_bits) ? args.shadow_output_count : 0);
    const auto survivor_uv = [&](const int32_t (&dropped_re)[kGlMaxDrops],
                                 const int32_t (&dropped_im)[kGlMaxDrops], int2 shrink, int target,
                                 const GLModUpDst& destination, int32_t finish_im_mont, int32_t& u,
                                 int32_t& v) {
        const GLSModConst modulus = limbs[destination.limb].smod;
        int64_t acc_re = 0, acc_im = 0;
#pragma unroll
        for (int d = 0; d < kGlMaxDrops; ++d) {
            if (d >= drop_count) break;
            const int32_t factor_r = args.constants->coef[d][target];
            acc_re += static_cast<int64_t>(dropped_re[d]) * factor_r;
            acc_im += static_cast<int64_t>(dropped_im[d]) * factor_r;
        }
        if (has_shrink) {
            const int32_t factor_r = args.constants->shift_coef_mont[target];
            acc_re += static_cast<int64_t>(shrink.x) * factor_r;
            acc_im += static_cast<int64_t>(shrink.y) * factor_r;
        }
        const int32_t mont_re = smul(gl_raw_bconv_finish_centered(acc_re, destination.p,
            destination.barrett_m), args.finish_m_mont[target], modulus.q, modulus.q_inv);
        const int32_t rooted_im = smul(gl_raw_bconv_finish_centered(acc_im, destination.p,
            destination.barrett_m), finish_im_mont, modulus.q, modulus.q_inv);
        u = mont_re + rooted_im;
        v = mont_re - rooted_im;
    };

    {
        // A missing target still runs its X NTT so warps stay converged.
        constexpr int PASS = 8, G = N / 16;
        constexpr int kLine = N + G;
        int32_t* const lines = shared;
        const int x0 = static_cast<int>(threadIdx.x);
        const size_t element = static_cast<size_t>(blockIdx.x) * N + x0;
        int32_t dropped_re[kGlMaxDrops], dropped_im[kGlMaxDrops];
        int2 shrink, sprout;
        const int32_t zero[kGlMaxDrops] = {};
        gl_sprout_rational_rescale(args, comp, element, 0, 0, zero, drop_count, shrink_bits,
                                   dropped_re, shrink.x, sprout.x);
        gl_sprout_rational_rescale(args, comp, element, 1, 0, zero, drop_count, shrink_bits,
                                   dropped_im, shrink.y, sprout.y);
        const int group = static_cast<int>(threadIdx.x / G);
        const int grp = static_cast<int>(threadIdx.x % G);
        const auto destination_of = [&](int target) {
            return target >= total_targets ? p_plan.dst[0] : target < args.survivor_count
                ? p_plan.dst[target] : args.shadow_dst[target - args.survivor_count];
        };
        for (int base = 0; base < total_targets; base += PASS) {
#pragma unroll
            for (int slot = 0; slot < PASS; ++slot) {
                const int target = base + slot;
                if (target >= total_targets) break;
                const bool survivor = target < args.survivor_count;
                const GLModUpDst destination = destination_of(target);
                const GLSModConst modulus = limbs[destination.limb].smod;
                const int32_t finish_im_mont = survivor
                    ? smul(args.finish_m_mont[target], destination.i_root, modulus.q, modulus.q_inv) : 0;
                int32_t u, v;
                if (survivor) {
                    survivor_uv(dropped_re, dropped_im, shrink, target, destination,
                                finish_im_mont, u, v);
                } else {
                    const int2 value = gl_ks_resplit_value(sprout.x, sprout.y, destination, modulus);
                    u = value.x;
                    v = value.y;
                }
                lines[slot * 2 * kLine + x0] = u;
                lines[(slot * 2 + 1) * kLine + x0] = v;
            }
            __syncthreads();
            {
                const GLLimbTables& table = limbs[destination_of(base + group / 2).limb];
                int32_t* const line = lines + group * kLine;
                int32_t w[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) w[e] = line[grp + G * e];
                __syncwarp();
                gl_x_fwd_line<N, G>(line, grp, (group % 2 ? table.x_minus : table.x_plus).fwd,
                                 table.smod.q, table.smod.q_inv, w);
            }
            __syncthreads();
#pragma unroll
            for (int slot = 0; slot < PASS; ++slot) {
                const int target = base + slot;
                if (target >= total_targets) break;
                const bool survivor = target < args.survivor_count;
                const int shadow = target - args.survivor_count;
                int32_t* const out_u = survivor ? args.corr_u[comp][target] : args.shadow_u[comp][shadow];
                int32_t* const out_v = survivor ? args.corr_v[comp][target] : args.shadow_v[comp][shadow];
                const int col = gl_x_smem_col<16>(x0);
                out_u[element] = lines[slot * 2 * kLine + col];
                out_v[element] = lines[(slot * 2 + 1) * kLine + col];
            }
            __syncthreads();
        }
    }

}

template <int N>
auto sprout_moddown_signed_kernel(const GLSproutModDownArgs& args) {
    return args.drop_count == 1 && args.shrink_bits != 0
        ? sprout_moddown_kernel<N, 1, true>
        : args.drop_count == 2 && args.shrink_bits == 0
            ? sprout_moddown_kernel<N, 2, false>
            : sprout_moddown_kernel<N, 0, false>;
}

}  // namespace

void launch_sprout_moddown(const GLSproutModDownArgs& args, const GLModUpPlan& p_plan,
                           const GLLimbTables* limbs, size_t elems, cudaStream_t stream, size_t n) {
    const dim3 grid(static_cast<unsigned>(elems / n), 1U, static_cast<unsigned>(args.component_count));
    const size_t shared = 16 * (n + n / 16) * sizeof(int32_t);
    const auto kernel = n == 128 ? sprout_moddown_signed_kernel<128>(args) : sprout_moddown_signed_kernel<256>(args);
    const unsigned threads = unsigned(n);
    void* params[] = {const_cast<GLSproutModDownArgs*>(&args),
                     const_cast<GLModUpPlan*>(&p_plan), &limbs, &elems};
    GL_CUDA_CHECK(cudaLaunchKernel(reinterpret_cast<const void*>(kernel),
                                  grid, threads, params, shared, stream));
    GL_CUDA_CHECK_LAST();
}

}  // namespace cuda_gl
