#include "runtime/gl_device_require.hpp"
#include "operations/core/gl_device_sprout.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <cuda_runtime_api.h>
#include "runtime/gl_device_array.hpp"

#include "runtime/cuda_check.cuh"
#include "operations/keyswitch/gl_keyswitch_kernel_args.hpp"
#include "math/ntt/ntt_tables.hpp"
#include "math/modular/smod.cuh"
#include "operations/keyswitch/gl_device_keyswitch.hpp"
#include "operations/core/gl_device_api.hpp"
#include "operations/core/gl_device_operation_internal.hpp"
#include "operations/arith/gl_device_matmul_kernels.hpp"
#include "operations/arith/gl_device_product.hpp"
#include "operations/core/gl_device_context_impl.hpp"
#include "operations/core/gl_device_y_tile.hpp"
#include "operations/keyswitch/gl_keyswitch_api.hpp"
#include "operations/arith/gl_device_product_internal.hpp"
#include "runtime/gl_device_plane_ops.hpp"
#include "gl/context/gl_context.hpp"

namespace cuda_gl {
namespace {

void sigma_gather(GLDeviceContext& ctx, const GLDeviceContext::SigmaLut& lut, GLDeviceCiphertext& ct,
                  const GLDeviceCiphertext& src, GLDevicePoly3D* b_out, const GLMutablePlanePairs& a_out,
                  size_t y_begin, const int32_t* const* replay_planes = nullptr, const unsigned* replay_y = nullptr,
                  bool reflect = false) {
    const size_t limbs = ct.limb_count(), total = limbs + ct.sprout_limb_count;
    gl_device_require(a_out.paired() && a_out.size() >= total, "sigma: staging shape mismatch");
    for (size_t first = 0; first < total; first += kSigmaGatherBatchMaxPlanes / 2) {
        const size_t take = std::min(total - first, size_t{kSigmaGatherBatchMaxPlanes / 2});
        std::array<GLSigmaGatherPlanePair, kSigmaGatherBatchMaxPlanes> batch{};
        for (size_t i = first; i < first + take; ++i) {
            const auto src_slot = [&](size_t c) { return i < limbs ? i : src.shadow_slot(c, i - limbs); };
            const auto dst_slot = [&](size_t c) { return i < limbs ? i : ct.shadow_slot(c, i - limbs); };
            GLSigmaGatherPlanePair* const pairs = &batch[2 * (i - first)];
            pairs[0] = {b_out ? b_out->plane(dst_slot(0), 0) : ct.comps[0]->plane(dst_slot(0), 0),
                        b_out ? b_out->plane(dst_slot(0), 1) : ct.comps[0]->plane(dst_slot(0), 1),
                        src.comps[0]->plane(src_slot(0), 0), src.comps[0]->plane(src_slot(0), 1)};
            pairs[1] = {a_out.u[i], a_out.v[i], src.comps[1]->plane(src_slot(1), 0), src.comps[1]->plane(src_slot(1), 1)};
            if (!reflect) continue;
            const size_t table = i < limbs ? i : ctx.shadow_table_base() + i - limbs;
            const auto roots = ctx.tables().i_roots(table);
            const auto& smod = ctx.tables().smod(table);
            for (size_t c = 0; c < 2; ++c)
                pairs[c].plus_i = roots[0], pairs[c].minus_i = roots[1], pairs[c].q = smod.q, pairs[c].q_inv = smod.q_inv;
        }
        launch_sigma_gather(batch.data(), 2 * take, lut.code[0], lut.code[1], ct.comps[0]->plane_elems(),
            lut.line_count, y_begin, replay_planes, replay_y, first, total, reflect ? ctx.n() : 0);
    }
}

void sigma_switch(GLDeviceContext& ctx, GLDeviceCiphertext& ct, GLKeyswitchKeySpec key,
                  GLMutablePlanePairs a, GLDevicePoly3D* b_out, double bits, bool copy_back,
                  const GLModDownOutput* output_store = nullptr) {
    if (ct.sprout_bits) ct.sprout_segment_bits = bits;
    auto term = gl_device_keyswitch_input(std::move(a), ct.limb_count(), key);
    term.source_segment_bits = bits;
    gl_device_run_keyswitch(ctx, ct, {&term, 1}, nullptr, false, b_out, output_store);
    if (!copy_back) return;
    std::vector<GLPlaneCopy> copies;
    for (size_t l = 0; l < b_out->limb_count(); ++l)
        for (size_t part = 0; part < GLDevicePoly3D::kPartCount; ++part)
            copies.push_back({ct.comps[0]->plane(l, part), b_out->plane(l, part)});
    gl_device_copy_planes(copies, b_out->plane_elems());
}

void sigma_core(GLDeviceContext& ctx, GLDeviceCiphertext& ct,
                GLDeviceContext::SigmaOp op, int64_t step, const char* who,
                const GLDeviceCiphertext* source = nullptr,
                const int32_t* const* replay_planes = nullptr, const unsigned* replay_y = nullptr,
                GLDevicePoly3D* b_tile = nullptr, const GLModDownOutput* output_store = nullptr) {
    const GLDeviceCiphertext& src = source ? *source : ct;
    gl_device_validate_rescale(ctx, ct, 0, 0);
    if (&src != &ct) gl_device_validate_rescale(ctx, src, 0, 0);
    const bool tile = ct.comps[0]->is_tile();
    const size_t extent = ct.comps[0]->y_extent();
    gl_device_require(ct.comp_count() == 2 && src.comp_count() == 2 && src.level == ct.level &&
        src.sprout_bits == ct.sprout_bits && src.sprout_limb_count == ct.sprout_limb_count &&
        (!ct.sprout_bits || src.shadow_slots == ct.shadow_slots) &&
        (src.comps[0]->y_extent() == extent || (tile && src.comps[0]->y_extent() == ctx.n())),
        "sigma: source/destination geometry mismatch");
    const auto& lut = ctx.sigma_lut(op, step);
    // A lazy bound past the shadow capacity folds before the switch.
    if (ct.sprout_bits && &src == &ct) gl_device_prepare_sprout(ctx, ct, [](double bits) { return bits; }, who);
    const double bits = src.active_sprout_segment_bits();
    if (ct.sprout_bits) gl_device_require_sprout_capacity(ctx, bits, who);
    const size_t total = ct.limb_count() + ct.sprout_limb_count;
    const GLKeyswitchKeySpec key{GLKeyswitchKind::Sigma,
        op == GLDeviceContext::SigmaOp::SlotwiseConjugate ? GLDeviceContext::SigmaOp::Conjugate : op, step};
    if (tile) {
        GLScratch memory(ctx.scratch(), gl_device_prepare_keyswitch(ctx, ct.level, ct.sprout_bits, extent, key));
        std::unique_ptr<GLDevicePoly3D> perm_b;
        if (&src == &ct && !b_tile) perm_b = std::make_unique<GLDevicePoly3D>(ctx.n(), ctx.phi(), ct.comps[0]->limb_count(), extent);
        GLDevicePoly3D* const b_out = b_tile ? b_tile : perm_b.get();
        auto a = gl_device_keyswitch_staging(ctx, ct);
        sigma_gather(ctx, lut, ct, src, b_out, a, 0, replay_planes, replay_y);
        sigma_switch(ctx, ct, key, std::move(a), b_out, bits, b_tile != nullptr, output_store);
        if (perm_b) std::swap(ct.comps[0], perm_b);
        return;
    }
    const size_t k = gl_device_keyswitch_tile(ctx, ct.level, ct.sprout_bits), n = ctx.n();
    GLScratch memory(ctx.scratch(), gl_device_prepare_keyswitch(ctx, ct.level, ct.sprout_bits, k, key));
    const auto b_buffer = [&] { return GLDevicePoly3D(n, ctx.phi(), ct.comps[0]->limb_count(), k); };
    GLCiphertextMetadata output;
    if (op != GLDeviceContext::SigmaOp::SlotwiseConjugate) {
        // X/W permutations are Y-local: each tile reads its own slices.
        std::optional<GLDevicePoly3D> buffer;
        if (&src == &ct) buffer.emplace(n, ctx.phi(), ct.comps[0]->limb_count(), k);
        for (size_t y = 0; y < n; y += k) {
            GLDeviceCiphertext view = gl_device_y_tile_view(ct, y, k);
            if (buffer) {
                sigma_core(ctx, view, op, step, who, nullptr, nullptr, nullptr, &*buffer);
            } else {
                const GLDeviceCiphertext source_view = gl_device_y_tile_view(src, y, k);
                sigma_core(ctx, view, op, step, who, &source_view);
            }
            output = view;
        }
    } else {
        // Gathering lo_j+1 before hi_j switches, and hi_j+1 before lo_j+1, reads only unwritten slices.
        gl_device_require(&src == &ct, "sigma: the slotwise conjugate runs in place");
        std::array<GLDevicePoly3D, 2> b{b_buffer(), b_buffer()};
        std::array<GLDevicePoly3D, 2> a{GLDevicePoly3D(n, ctx.phi(), total, k), GLDevicePoly3D(n, ctx.phi(), total, k)};
        const size_t pairs = n / (2 * k);
        const auto tile_y = [&](size_t j, size_t h) { return h ? n - j * k - k : j * k; };
        const auto gather = [&](size_t j, size_t h) {
            GLDeviceCiphertext view = gl_device_y_tile_view(ct, tile_y(j, h), k);
            sigma_gather(ctx, lut, view, ct, &b[h], gl_device_mutable_plane_pairs(a[h], total), tile_y(j, h),
                         nullptr, nullptr, true);
        };
        gather(0, 0);
        gather(0, 1);
        for (size_t j = 0; j < pairs; ++j)
            for (size_t h = 0; h < 2; ++h) {
                GLDeviceCiphertext view = gl_device_y_tile_view(ct, tile_y(j, h), k);
                sigma_switch(ctx, view, key, gl_device_mutable_plane_pairs(a[h], total), &b[h], bits, true);
                output = view;
                if (j + 1 < pairs) gather(j + 1, h);
            }
    }
    gl_device_finish_tiles(ct, output);
}

void apply_sigma_op(GLDeviceContext& ctx,
                    GLDeviceCiphertext& ct,
                    GLDeviceContext::SigmaOp op,
                    int64_t step,
                    const char* who) {
    gl_device_require(ct.comp_count() == 2,
            (std::string(who) + ": expected a 2-component ciphertext").c_str());
    gl_device_validate_rescale(ctx, ct, 0, 0);
    (void)gl_device_prepare_automorphism(ctx, ct.level, ct.sprout_bits, op, step, ct.comps[0]->y_extent());
    gl_device_require(!ct.state_known || ct.domain == GLDomain::EvalXW || ct.domain == GLDomain::EvalXYW,
        "automorphism requires evaluated X/W");
    const bool y_eval = !ct.state_known || ct.domain == GLDomain::EvalXYW;
    if (y_eval) gl_device_eval_y_inplace(ctx, ct, true);
    sigma_core(ctx, ct, op, step, who);
    if (y_eval) gl_device_eval_y_inplace(ctx, ct, false);
}

}  // namespace

void gl_device_rotate_x_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, int64_t step) {
    if (step % static_cast<int64_t>(ctx.n()) == 0) return;
    apply_sigma_op(ctx, ct, GLDeviceContext::SigmaOp::RotateX, step, "rotate X");
}
void gl_device_rotate_w_inplace(GLDeviceContext& ctx, GLDeviceCiphertext& ct, int64_t step) {
    if (step % static_cast<int64_t>(ctx.phi()) == 0) return;
    apply_sigma_op(ctx, ct, GLDeviceContext::SigmaOp::RotateW, step, "rotate W");
}

namespace {

GLCiphertextMetadata dot_metadata(GLDeviceContext& ctx, std::span<const GLDeviceCiphertext* const> srcs, long double scale,
                                  double sprout_bits) {
    const GLDeviceCiphertext& src = *srcs[0];
    for (const GLDeviceCiphertext* s : srcs) {
        gl_device_require(s->comp_count() == 2 && s->comps[0]->is_tile() && s->side_limb_count == 0 &&
                          s->level == src.level && s->scale == src.scale && s->sprout_bits == src.sprout_bits &&
                          (!s->state_known || s->domain == GLDomain::EvalXW),
                          "plaintext dot: EvalXW tiles at one level, scale and sprout");
    }
    gl_device_validate_rescale(ctx, src, 0, 0);
    GLCiphertextMetadata metadata =
        gl_device_product_metadata(ctx, src, scale, -1, &const_cast<GLDeviceCiphertext&>(src), sprout_bits, true);
    if (src.sprout_bits) {
        metadata.sprout_segment_bits += std::log2(static_cast<double>(srcs.size()));
        gl_device_require_sprout_capacity(ctx, metadata.sprout_segment_bits, "plaintext dot");
    }
    return metadata;
}

GLDeviceCiphertext dot_output(GLDeviceContext& ctx, const GLDeviceCiphertext& src, GLCiphertextMetadata metadata) {
    GLDeviceCiphertext out = gl_device_allocate_active_like(ctx, src);
    std::tie(metadata.shadow_base_slot, metadata.shadow_slots, metadata.side_base_slot) =
        std::tuple{out.shadow_base_slot, out.shadow_slots, out.side_base_slot};
    static_cast<GLCiphertextMetadata&>(out) = metadata;
    return out;
}

int32_t* dot_plane(const GLDeviceCiphertext& s, size_t comp, size_t z) {
    return s.comps[comp]->plane(z < s.limb_count() ? z : s.shadow_slot(comp, z - s.limb_count()), 0);
}

}  // namespace

GLDeviceCiphertext gl_device_columns_dot(GLDeviceContext& ctx, std::span<const GLDeviceCiphertext* const> srcs,
                                         const GLColumnSlab& slab, const GLRescaleStep& step) {
    const GLDeviceCiphertext& src = *srcs[0];
    const size_t limbs = src.limb_count() + src.sprout_limb_count;
    gl_device_require(!srcs.empty() && slab.count == srcs.size() && slab.level == src.level && slab.limbs == limbs,
                      "columns dot: one slab plaintext per source, at its level");
    GLDeviceCiphertext out = dot_output(ctx, src, dot_metadata(ctx, srcs, slab.scale, double(slab.sprout_bits)));
    for (size_t first = 0; first < srcs.size(); first += kWDotTerms) {
        const size_t terms = std::min<size_t>(kWDotTerms, srcs.size() - first);
        auto planes = std::make_unique<GLWDotPlanes>();
        planes->pt = static_cast<const int32_t*>(slab.data.get());
        for (size_t z = 0; z < limbs; ++z) {
            for (size_t k = 0; k < terms; ++k) {
                const GLDeviceCiphertext& s = *srcs[first + k];
                planes->b[k][z] = dot_plane(s, 0, z);
                planes->a[k][z] = dot_plane(s, 1, z);
            }
            planes->out_b[z] = dot_plane(out, 0, z);
            planes->out_a[z] = dot_plane(out, 1, z);
            planes->limb[z] = static_cast<uint32_t>(z < src.limb_count() ? z : ctx.shadow_table_base() + z - src.limb_count());
        }
        launch_w_dot(*planes, int(terms), int(first), int(limbs), ctx.tables().device_limb_tables(),
                     static_cast<uint32_t>(ctx.n()), first != 0);
    }
    gl_device_rescale_inplace(ctx, out, step);
    return out;
}

void gl_device_slotwise_conjugate_inplace(GLDeviceContext& ctx,
                                          GLDeviceCiphertext& ct) {
    gl_device_require(ct.comps.size() == 2 && ct.comps[0] != nullptr && ct.comps[1] != nullptr &&
        ct.side_limb_count == 0 && ct.comps[0]->y_extent() == ctx.n() && ct.comps[1]->y_extent() == ctx.n(),
        "gl_device_slotwise_conjugate_inplace: requires a full payload without ModRaise side limbs");
    apply_sigma_op(ctx, ct, GLDeviceContext::SigmaOp::SlotwiseConjugate, 0,
                   "gl_device_slotwise_conjugate_inplace");
}

void gl_device_conjugate_evalxw_inplace(GLDeviceContext& ctx,
                                        GLDeviceCiphertext& ct) {
    sigma_core(ctx, ct, GLDeviceContext::SigmaOp::Conjugate, 0, "conjugate");
}

void gl_device_conjugate_evalxw_tile_replay(
    GLDeviceContext& ctx, GLDeviceCiphertext& dst, const GLDeviceCiphertext& src,
    const int32_t* const* source_planes, const unsigned* y_index, const GLModDownOutput* output_store) {
    gl_device_require(source_planes && y_index &&
        src.comp_count() == 2 && dst.comp_count() == 2 &&
        src.comps[0] && dst.comps[0] && dst.comps[0]->is_tile() &&
        (src.comps[0]->y_extent() == ctx.n() || src.comps[0]->y_extent() == dst.comps[0]->y_extent()),
        "replay conjugate requires a full or matching tile source");
    sigma_core(ctx, dst, GLDeviceContext::SigmaOp::Conjugate, 0,
        "replay tiled conjugate", &src, source_planes, y_index, nullptr, output_store);
}

}  // namespace cuda_gl
