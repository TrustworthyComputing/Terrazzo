#include "runtime/gl_device_require.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>
#include "runtime/gl_device_array.hpp"

#include "runtime/cuda_check.cuh"
#include "math/ntt/cuda_gl_ntt_api.hpp"
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/core/gl_device_operand_views.hpp"
#include "operations/arith/gl_device_product_internal.hpp"
#include "math/elementwise/gl_elementwise.hpp"
#include "operations/arith/gl_device_matmul_kernels.hpp"
#include "runtime/gl_device_batch.cuh"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "runtime/gl_device_plane_ops.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"

#include "gl/encoding/gl_encoding.hpp"
#include "gl/parameters/gl_params.hpp"
#include "math/fft.hpp"

namespace cuda_gl {
namespace {

inline int32_t gl_device_weight_i_root_r2(GLDeviceContext& ctx, size_t limb) {
    const GLSModConst& sm = ctx.tables().smod(limb);
    const uint64_t q = static_cast<uint32_t>(sm.q);
    const uint64_t r2 = sm.r2 < 0 ? static_cast<int64_t>(sm.r2) + q : sm.r2;
    return gl_host_centered(ctx.tables().split_info(limb).i_root * r2 % q, q);
}

constexpr size_t kMaxMatmulAddPlanes = 8;

void check_matmul(const GLDeviceContext& ctx, const GLDeviceCiphertext& ct, const GLResidueOperand& op, const char* who) {
    const std::string w(who);
    gl_device_require(ct.comp_count() == 2 && ct.comps[0] && ct.comps[1], (w + ": expected a 2-component ciphertext").c_str());
    gl_device_require(op.data() && op.n == ctx.n() && ct.level == op.level && ct.level <= ctx.max_level(),
                      (w + ": the operator's ring or level differs").c_str());
}

void check_matmul(const GLDeviceContext& ctx, const GLDeviceCiphertext& ct, const GLIfftOperandView& tile, const char* who) {
    const std::string w(who);
    gl_device_require(ct.comp_count() == 2 && ct.comps[0] && ct.comps[1], (w + ": expected a 2-component ciphertext").c_str());
    gl_device_require(tile.packed && tile.n == ctx.n(), (w + ": null IFFT payload or another n").c_str());
    gl_device_require(std::isfinite(tile.plaintext_scale) && tile.plaintext_scale > 0.0 &&
                      std::isfinite(tile.coefficient_multiplier) && tile.coefficient_multiplier > 0.0 &&
                      std::isfinite(tile.plaintext_scale * tile.coefficient_multiplier),
                      (w + ": plaintext scale and multiplier must be finite and positive").c_str());
    gl_device_require(ct.level <= ctx.max_level() && ct.side_limb_count == 0,
                      (w + ": level above max_level() or ModRaise side limbs").c_str());
    const size_t fold_bits = ctx.params().getSproutConfig().top_sprout_bits;
    gl_device_require(!ct.sprout_limb_count || !ct.sprout_bits || (ct.limb_count() >= 3 && fold_bits > 0 && fold_bits < 63),
                      (w + ": sprout encoding needs three Q limbs and a fold width below 63").c_str());
}

}  // namespace

GLColumnSlab gl_device_encode_columns(GLDeviceContext& ctx, const void* u, const void* tx, const void* mwt, size_t count,
                                      size_t columns, size_t level, long double scale) {
    const size_t n = ctx.n(), phi = ctx.phi(), elems = n * phi;
    gl_device_require(level <= ctx.max_level() && count > 0 && scale > 0.0L && phi % columns == 0,
                      "column encode: invalid level, count or columns");
    const GLDeviceBuffer stage = gl_device_make_buffer(count * n * columns * 2 * sizeof(float), nullptr);
    const GLDeviceBuffer coefficients = gl_device_make_buffer(count * elems * 2 * sizeof(float), nullptr);
    launch_column_transforms(u, tx, mwt, stage.get(), coefficients.get(), uint32_t(count), uint32_t(n), uint32_t(phi),
                             uint32_t(columns));
    // A product only needs the plaintext modulo the level's sprout.
    const size_t units = level + 1, sprout_bits = ctx.params().getSproutBits(level);
    const size_t limbs = units + (sprout_bits ? ctx.shadow_count() : 0);
    GLColumnSlab slab{gl_device_make_buffer(count * limbs * 2 * elems * sizeof(int32_t), nullptr), count, limbs,
                      level, sprout_bits, scale};
    std::vector<GLGatheredPlane> planes;
    for (size_t k = 0; k < count; ++k)
        for (size_t z = 0; z < limbs; ++z)
            planes.push_back({static_cast<int32_t*>(slab.data.get()) + (k * limbs + z) * 2 * elems,
                              static_cast<uint32_t>(z < units ? z : ctx.shadow_table_base() + z - units),
                              z < units ? 0u : uint32_t(sprout_bits), uint32_t(k)});
    launch_residues_x(coefficients.get(), planes.data(), planes.size(), ctx.tables().device_limb_tables(), double(scale),
                      uint32_t(n), uint32_t(phi));
    return slab;
}

namespace {

// The operand rounded to residues once per limb and part: phi W-evaluated matrices (per_w) or one shared matrix.
GLResidueOperand residue_operand(GLDeviceContext& ctx, const GLIfftOperandView& op, const GLDeviceCiphertext& src) {
    gl_device_require(!op.per_w || !op.fp32 || op.blocks,
        "PCMM: per-W operands are FP64 or binary16 payloads, or FP32 or binary16 blocks");
    GLResidueOperand out;
    out.level = src.level;
    out.scale = gl_device_pcmm_operand_scale(op);
    out.n = ctx.n();
    out.w_extent = op.per_w ? ctx.phi() : 1;
    out.unit_count = src.level + 1;
    out.shadow_count = src.sprout_bits ? ctx.shadow_count() : 0;
    out.data_owner = gl_device_make_buffer(out.bytes(), nullptr);
    const auto fold_bits = static_cast<uint32_t>(ctx.params().getSproutConfig().top_sprout_bits);
    GLNTTLaunch transform;
    for (size_t first = 0; first < out.slot_count(); first += kMaxPerWOperandSlots) {  // one launch per slot batch
        GLArray<GLPerWOperandSlot, kMaxPerWOperandSlots> slots{};
        const auto slot_count = static_cast<uint32_t>(std::min<size_t>(kMaxPerWOperandSlots, out.slot_count() - first));
        for (size_t k = 0; k < slot_count; ++k) {
            const size_t slot = first + k;
            const bool shadow = slot >= out.unit_count;
            const auto limb = static_cast<uint32_t>(shadow ? ctx.shadow_table_base() + slot - out.unit_count : slot);
            slots[k] = {out.matrix(slot, 0), out.matrix(slot, 1), limb, shadow ? fold_bits : 0,
                        gl_device_weight_i_root_r2(ctx, limb)};
            for (uint32_t part = 0; part < 2; ++part) transform.planes.push_back({out.matrix(slot, part), limb, part});
        }
        if (op.blocks)
            launch_per_w_block_operand(static_cast<const float*>(op.packed), static_cast<const float*>(op.selectors),
                op.blocks, slots, slot_count, ctx.tables().device_limb_tables(),
                op.coefficient_multiplier, static_cast<uint32_t>(out.n), static_cast<uint32_t>(out.w_extent));
        else
            launch_operand(op.packed, op.fp32, slots, slot_count, ctx.tables().device_limb_tables(),
                op.coefficient_multiplier, out.w_extent * out.n * out.n,
                op.per_w || op.coefficient_basis ? 0 : static_cast<uint32_t>(std::countr_zero(out.n)));
    }
    if (op.per_w) gl_device_ntt(transform, ctx.tables(), GLAxis::W, ctx.n());
    return out;
}

std::vector<GLMatmulPlane> matmul_slots(GLDeviceContext& ctx, GLDeviceCiphertext& dst,
    const GLDeviceCiphertext& src, const GLResidueOperand& weight, bool grafted) {
    std::vector<GLMatmulPlane> slots;
    for_each_ciphertext_plane_pair(dst, src, src.limb_count(),
        grafted ? src.sprout_limb_count : 0,
        [&](size_t, GLCiphertextPlaneKind kind, size_t index, size_t part,
            int32_t* out, const int32_t* in) {
            const bool shadow = kind == GLCiphertextPlaneKind::Shadow;
            GLMatmulPlane plane;
            plane.out = out;
            plane.in = in;
            plane.part = part;
            plane.limb = shadow ? ctx.shadow_table_base() + index : index;
            plane.b = weight.matrix(shadow ? weight.unit_count + index : index, part);
            plane.per_w = weight.w_extent > 1;
            slots.push_back(plane);
        });
    return slots;
}

void launch_weight(GLDeviceContext& ctx, const GLArray<GLMatmulPlane, kMaxMatmulPlanes>& batch, int count) {
    launch_matmul(batch, count, ctx.tables().device_limb_tables(), ctx.phi() * ctx.n(), ctx.n());
}

void matmul_gemm(GLDeviceContext& ctx, GLDeviceCiphertext& dst,
                 const GLDeviceCiphertext& src, const GLResidueOperand& weight, bool grafted) {
    const auto planes = matmul_slots(ctx, dst, src, weight, grafted);
    gl_device_for_each_batch<GLMatmulPlane, kMaxMatmulPlanes>(planes, [&](const auto& batch, int count) {
        launch_weight(ctx, batch, count);
    });
}

// The accumulator is EvalXW.
void matmul_accumulate_streamed(GLDeviceContext& ctx, GLDeviceCiphertext& dst,
    const GLDeviceCiphertext& src, const GLResidueOperand& weight, bool subtract, bool input_xw) {
    auto planes = matmul_slots(ctx, dst, src, weight, src.sprout_bits != 0);
    if (input_xw) {
        for (auto& plane : planes) plane.accumulate = subtract ? -1 : 1;
        gl_device_for_each_batch<GLMatmulPlane, kMaxMatmulPlanes>(planes, [&](const auto& batch, int count) {
            launch_weight(ctx, batch, count);
        });
        return;
    }
    GLDevicePoly3D scratch(ctx.n(), ctx.phi(), kMaxMatmulAddPlanes / 2, ctx.n());
    for (size_t base = 0; base < planes.size(); base += kMaxMatmulAddPlanes) {
        const size_t count = std::min(kMaxMatmulAddPlanes, planes.size() - base);
        GLArray<GLMatmulPlane, kMaxMatmulPlanes> batch{};
        GLNTTLaunch transform;
        transform.dir = GLNTTDirection::kInverse;
        std::vector<GLLinearPlane> sums;
        for (size_t j = 0; j < count; ++j) {
            auto plane = planes[base + j];
            auto* temporary = scratch.plane(j / 2, j % 2);
            const GLSModConst& c = ctx.tables().smod(plane.limb);
            sums.push_back(gl_linear_plane(plane.out, temporary, subtract ? -c.one_mont : c.one_mont, c, true));
            transform.planes.push_back({temporary, plane.limb, plane.part, plane.in});
            plane.in = plane.out = temporary;
            batch[j] = plane;
        }
        gl_device_ntt(transform, ctx.tables(), GLAxis::Y, ctx.n());
        launch_weight(ctx, batch, count);
        launch_add(sums, scratch.plane_elems(), subtract);
    }
}

auto plaintext_sprout_fold(const GLHostContext& ctx) {
    const auto& splits = ctx.bases.q.splits;
    const uint64_t q0 = splits[0].modulus, q1 = splits[1].modulus, q2 = splits[2].modulus;
    const unsigned __int128 q01 = static_cast<unsigned __int128>(q0) * q1;
    const unsigned __int128 q012 = q01 * q2;
    const uint64_t inv01 = mod_inverse(q0 % q1, q1);
    const uint64_t inv012 = mod_inverse(static_cast<uint64_t>(q01 % q2), q2);
    const size_t bits = ctx.params.getSproutConfig().top_sprout_bits;
    return [=](uint64_t r0, uint64_t r1, uint64_t r2) -> int64_t {
        const uint64_t t1 = static_cast<uint64_t>(
            static_cast<unsigned __int128>((r1 + q1 - r0 % q1) % q1) * inv01 % q1);
        const unsigned __int128 x01 = r0 + static_cast<unsigned __int128>(q0) * t1;
        const uint64_t t2 = static_cast<uint64_t>(
            static_cast<unsigned __int128>((r2 + q2 - x01 % q2) % q2) * inv012 % q2);
        const unsigned __int128 x = x01 + q01 * t2;
        const __int128 centered = static_cast<__int128>(x) -
            (x > q012 / 2 ? static_cast<__int128>(q012) : 0);
        return gl_sprout_center(static_cast<int64_t>(
            static_cast<uint64_t>(centered) & ((uint64_t{1} << bits) - 1)), bits);
    };
}

void compact_slot(const GLPoly3D& p,
                  const GLHostMont& mont,
                  size_t n,
                  size_t phi,
                  int32_t* dst_u,
                  int32_t* dst_v) {
    gl_device_require<std::runtime_error>(p.phi_p == 1 || p.phi_p == phi,
        "matmul operator: invalid W-constant plaintext shape");
    for (size_t k = 0; k < n; ++k) {
        for (size_t y = 0; y < n; ++y) {
            const uint64_t u = p.u(k, y, 0);
            const uint64_t v = p.v(k, y, 0);
            if (p.phi_p != 1) {
                gl_device_require<std::runtime_error>(
                    p.u(k, y, phi - 1) == u && p.v(k, y, phi - 1) == v &&
                    p.u(k, y, 1) == u && p.v(k, y, 1) == v,
                    "matmul operator: operator plaintext is not W-constant");
            }
            dst_u[k * n + y] = gl_host_to_mont_centered(u, mont);
            dst_v[k * n + y] = gl_host_to_mont_centered(v, mont);
        }
    }
}

}  // namespace

GLResidueOperand gl_device_matmul_operator_from_polys(GLDeviceContext& ctx, const MyVector<GLPoly3D>& polys,
                                                      size_t level, long double scale) {
    const size_t n = ctx.n();
    const size_t phi = ctx.phi();
    gl_device_require(level <= ctx.max_level() && polys.size() == level + 1 && scale > 0.0L,
        "gl_device_matmul_operator: invalid level, limb count or scale");

    const GLHostContext& cpu = ctx.host();

    GLResidueOperand op;
    op.level = level;
    op.scale = scale;
    op.n = n;
    op.unit_count = level + 1;

    const bool want_shadow = ctx.shadow_count() > 0 && level + 1 >= 3;
    op.shadow_count = want_shadow ? ctx.shadow_count() : 0;

    const size_t elems = n * n;
    std::vector<int32_t> host(op.slot_count() * 2 * elems, 0);

    for (size_t l = 0; l < op.unit_count; ++l) {
        compact_slot(polys[l], ctx.tables().host_mont(l), n, phi,
                     host.data() + (l * 2 + 0) * elems,
                     host.data() + (l * 2 + 1) * elems);
    }

    if (want_shadow) {
        const auto& q_infos = cpu.bases.q.splits;
        const auto& s_infos = cpu.bases.sprout.splits;
        gl_device_require(s_infos.size() >= op.shadow_count,
            "matmul operator: missing sprout split info");
        const auto fold = plaintext_sprout_fold(cpu);
        for (size_t k = 0; k < n; ++k) {
            for (size_t y = 0; y < n; ++y) {
                const auto ri0 =
                    split_to_real_imag(polys[0].u(k, y, 0), polys[0].v(k, y, 0), q_infos[0]);
                const auto ri1 =
                    split_to_real_imag(polys[1].u(k, y, 0), polys[1].v(k, y, 0), q_infos[1]);
                const auto ri2 =
                    split_to_real_imag(polys[2].u(k, y, 0), polys[2].v(k, y, 0), q_infos[2]);
                const int64_t m_re = fold(ri0.first, ri1.first, ri2.first);
                const int64_t m_im = fold(ri0.second, ri1.second, ri2.second);
                for (size_t j = 0; j < op.shadow_count; ++j) {
                    const auto uv = signed_to_split({m_re, m_im}, s_infos[j]);
                    const GLHostMont& mont = ctx.tables().host_mont(ctx.shadow_table_base() + j);
                    const size_t slot = op.unit_count + j;
                    host[(slot * 2 + 0) * elems + k * n + y] =
                        gl_host_to_mont_centered(uv.first, mont);
                    host[(slot * 2 + 1) * elems + k * n + y] =
                        gl_host_to_mont_centered(uv.second, mont);
                }
            }
        }
    }

    op.data_owner = gl_device_upload(host.data(), op.bytes());
    return op;
}

void gl_device_matmul_gemm_coeff_inplace(
    GLDeviceContext& ctx,
    GLDeviceCiphertext& ct,
    const GLResidueOperand& op) {
    check_matmul(ctx, ct, op,
                 "gl_device_matmul_gemm_coeff_inplace");
    gl_device_require(ct.sprout_bits == 0 && ct.sprout_limb_count == 0 && ct.side_limb_count == 0,
        "the coefficient GEMM requires a sprout-free Q basis");
    gl_device_require(op.w_extent == 1, "the coefficient GEMM takes one matrix for every W point");
    const auto metadata = gl_device_product_metadata(ctx, ct, op.scale);
    matmul_gemm(ctx, ct, ct, op, /*grafted=*/false);
    static_cast<GLCiphertextMetadata&>(ct) = metadata;
}

namespace {
GLCiphertextMetadata check_product(GLDeviceContext& ctx, const GLDeviceCiphertext& src,
    const GLResidueOperand& weight, bool eval_xw, GLDeviceCiphertext* mutable_src = nullptr) {
    gl_device_check_product_input(ctx, src);
    check_matmul(ctx, src, weight, "PCMM");
    gl_device_require(!src.state_known || src.domain == GLDomain::EvalXW ||
        (!eval_xw && src.domain == GLDomain::EvalXYW), "PCMM input domain mismatch");
    gl_device_require(!src.sprout_bits || weight.shadow_count >= src.sprout_limb_count,
        "PCMM needs sprout matrices for sprout_bits > 0");
    return gl_device_product_metadata(ctx, src, weight.scale, -1, mutable_src);
}

// The output is EvalXW.
void dispatch_matmul(GLDeviceContext& ctx, GLDeviceCiphertext& dst,
    const GLDeviceCiphertext& src, const GLResidueOperand& weight, bool eval_xw) {
    const auto metadata = check_product(ctx, src, weight, eval_xw, &dst == &src ? &dst : nullptr);
    const bool input_xw = src.state_known ? src.domain == GLDomain::EvalXW : eval_xw;
    const bool grafted = src.sprout_bits != 0;
    // Each GEMM block stages its rows over all Y before writing them back, so dst may alias src.
    const bool in_place = &dst == &src;
    if (!in_place) {
        GLCiphertextMetadata output_metadata(src);
        output_metadata.shadow_base_slot = src.shadow_slots ? src.limb_count() : 0;
        dst = gl_device_allocate_ciphertext(ctx, output_metadata, src.comp_count(), ctx.n());
    }
    if (!input_xw) {
        if (in_place) gl_device_eval_y_inplace(ctx, dst, true);
        else gl_device_eval_y(ctx, dst, src, true);
    }
    matmul_gemm(ctx, dst, input_xw && !in_place ? src : dst, weight, grafted);
    const auto shadow_base = dst.shadow_base_slot;
    static_cast<GLCiphertextMetadata&>(dst) = metadata;
    dst.shadow_base_slot = shadow_base;
    if (dst.state_known) dst.set_state(GLDomain::EvalXW, dst.message_state);
}

void accumulate_matmul(GLDeviceContext& ctx, GLDeviceCiphertext& dst,
    const GLDeviceCiphertext& src, const GLResidueOperand& weight, bool subtract, bool eval_xw) {
    const auto metadata = check_product(ctx, src, weight, eval_xw);
    const bool input_xw = src.state_known ? src.domain == GLDomain::EvalXW : eval_xw;
    gl_device_require(!dst.state_known || dst.domain == GLDomain::EvalXW, "PCMM accumulator domain mismatch");
    gl_device_check_product_input(ctx, dst);
    gl_device_require(dst.level == src.level && dst.sprout_bits == src.sprout_bits && dst.scale == metadata.scale &&
                      (!src.state_known || !dst.state_known || src.message_state == dst.message_state),
                      "PCMM: the accumulator must match the unrescaled product boundary");
    const double bits = src.sprout_bits ? gl_device_prepare_sprout(ctx, dst, [&](double b) {
        return gl_device_sprout_sum_segment_bits(metadata.sprout_segment_bits, b);
    }, "PCMM accumulator") : 0;
    matmul_accumulate_streamed(ctx, dst, src, weight, subtract, input_xw);
    if (dst.sprout_bits) dst.sprout_segment_bits = bits;
    if (!metadata.exact_scale.configured) dst.exact_scale = {};
}
}  // namespace

void gl_device_matmul(GLDeviceContext& ctx, GLDeviceCiphertext& dst,
    const GLDeviceCiphertext& src, const GLIfftOperandView& weight) {
    check_matmul(ctx, src, weight, "PCMM");
    dispatch_matmul(ctx, dst, src, residue_operand(ctx, weight, src), weight.coefficient_basis);
}

long double gl_device_pcmm_operand_scale(const GLIfftOperandView& op) {
    return static_cast<long double>(op.plaintext_scale) * op.coefficient_multiplier;
}

void gl_device_matmul_accumulate(GLDeviceContext& ctx, GLDeviceCiphertext& dst,
    const GLDeviceCiphertext& src, const GLIfftOperandView& weight, bool subtract) {
    check_matmul(ctx, src, weight, "PCMM");
    accumulate_matmul(ctx, dst, src, residue_operand(ctx, weight, src), subtract, weight.coefficient_basis);
}

}  // namespace cuda_gl
