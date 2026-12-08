#ifndef CUDA_GL_RADER_W_COMMON_CUH
#define CUDA_GL_RADER_W_COMMON_CUH

constexpr int kPhi = 256;
constexpr int kLanes = 32;
constexpr int kThreads = 512;
constexpr int kElems = kPhi * kLanes / kThreads;
static_assert(kElems == 16, "the stride-16 / consecutive-16 ownership pairs assume E = 16");
constexpr int kSliceThroughputLanes = 8;

constexpr int kMaxPlanesPerLaunch = 256;

constexpr int kMaxSlicePlanesPerLaunch = 1024;

__device__ __forceinline__ uint32_t csub(
    uint32_t value, uint32_t q) {
    const uint32_t reduced = value - q;
    return min(value, reduced);
}

__device__ __forceinline__ uint32_t shoup_mul_lazy(
    uint32_t value, GLShoup constant, uint32_t q) {
    const uint32_t estimate = __umulhi(value, constant.quotient);
    return value * constant.value - estimate * q;
}

// gl_lift as one min.u32, which keeps these kernels' schedule.
__device__ __forceinline__ int32_t from_centered(int32_t value, uint32_t q) {
    uint32_t r;
    asm("min.u32 %0, %1, %2;" : "=r"(r) : "r"(static_cast<uint32_t>(value)), "r"(static_cast<uint32_t>(value) + q));
    return static_cast<int32_t>(r);
}

__device__ __forceinline__ int32_t center_lazy(
    uint32_t value, uint32_t q) {
    uint32_t r = csub(value, q);
    asm("{.reg .pred p; setp.gt.u32 p, %0, %1; @p sub.u32 %0, %0, %2;}" : "+r"(r) : "r"(q >> 1), "r"(q));
    return static_cast<int32_t>(r);
}

__device__ __forceinline__ void ct_shoup(
    int32_t& a, int32_t& b, GLShoup root, uint32_t q, bool unity) {
    const uint32_t u = csub(static_cast<uint32_t>(a), q);
    uint32_t t = static_cast<uint32_t>(b);
    if (!unity) t = shoup_mul_lazy(t, root, q);
    t = csub(t, q);
    a = static_cast<int32_t>(u + t);
    b = static_cast<int32_t>(u + q - t);
}

__device__ __forceinline__ void gs_shoup(
    int32_t& a, int32_t& b, GLShoup root, uint32_t q, bool unity) {
    const uint32_t u = csub(static_cast<uint32_t>(a), q);
    const uint32_t v = csub(static_cast<uint32_t>(b), q);
    const uint32_t difference = u + q - v;
    a = static_cast<int32_t>(u + v);
    b = static_cast<int32_t>(unity
        ? difference
        : shoup_mul_lazy(difference, root, q));
}

__device__ __forceinline__ GLShoup shoup_ldg(const GLShoup* p) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
    return {v.x, v.y};
}

// Even base: one 16-byte load serves k and k ^ 1.
__device__ __forceinline__ GLShoup shoup_ldg_even(const GLShoup* base, int k) {
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(base + (k & ~1)));
    return (k & 1) ? GLShoup{w.z, w.w} : GLShoup{w.x, w.y};
}

// A stage's first twiddle is 1: the stride stages skip its multiply.
template <bool BLOCK, int HALF>
__device__ __forceinline__ void ct_stage_shoup31(
    int32_t* v, const GLShoup* __restrict__ table, int g, uint32_t q) {
    constexpr int M = BLOCK ? 128 / HALF : 8 / HALF;
    const int gi = BLOCK ? g * (8 / HALF) : 0;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
        if ((i & HALF) == 0) {
            ct_shoup(
                v[i], v[i + HALF], BLOCK && HALF == 8 ? shoup_ldg(table + M + gi + i / (2 * HALF))
                    : shoup_ldg_even(table + M + gi, i / (2 * HALF)), q,
                BLOCK ? (g == 0 && i == 0) : (i < HALF));
        }
    }
}

template <bool BLOCK, int HALF>
__device__ __forceinline__ void gs_stage_shoup31(
    int32_t* v, const GLShoup* __restrict__ table, int g, uint32_t q) {
    constexpr int M = BLOCK ? 128 / HALF : 8 / HALF;
    const int gi = BLOCK ? g * (8 / HALF) : 0;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
        if ((i & HALF) == 0) {
            gs_shoup(
                v[i], v[i + HALF], BLOCK && HALF == 8 ? shoup_ldg(table + M + gi + i / (2 * HALF))
                    : shoup_ldg_even(table + M + gi, i / (2 * HALF)), q,
                BLOCK ? (g == 0 && i == 0) : (i < HALF));
        }
    }
}

__device__ __forceinline__ void ct_length16_stride_shoup31(
    int32_t* v, const GLShoup* __restrict__ table, uint32_t q) {
    // Canonical inputs: the first stage's unity butterflies need no csub.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t a = v[i], b = v[i + 8];
        v[i] = static_cast<int32_t>(a + b);
        v[i + 8] = static_cast<int32_t>(a + q - b);
    }
    ct_stage_shoup31<false, 4>(v, table, 0, q);
    ct_stage_shoup31<false, 2>(v, table, 0, q);
    ct_stage_shoup31<false, 1>(v, table, 0, q);
}

__device__ __forceinline__ void ct_length16_block_shoup31(
    int32_t* v, const GLShoup* __restrict__ table, int g, uint32_t q) {
    ct_stage_shoup31<true, 8>(v, table, g, q);
    ct_stage_shoup31<true, 4>(v, table, g, q);
    ct_stage_shoup31<true, 2>(v, table, g, q);
    ct_stage_shoup31<true, 1>(v, table, g, q);
}

__device__ __forceinline__ void gs_length16_block_shoup31(
    int32_t* v, const GLShoup* __restrict__ table, int g, uint32_t q) {
    gs_stage_shoup31<true, 1>(v, table, g, q);
    gs_stage_shoup31<true, 2>(v, table, g, q);
    gs_stage_shoup31<true, 4>(v, table, g, q);
    gs_stage_shoup31<true, 8>(v, table, g, q);
}

__device__ __forceinline__ void gs_length16_stride_first3_shoup31(
    int32_t* v, const GLShoup* __restrict__ table, uint32_t q) {
    gs_stage_shoup31<false, 1>(v, table, 0, q);
    gs_stage_shoup31<false, 2>(v, table, 0, q);
    gs_stage_shoup31<false, 4>(v, table, 0, q);
}

struct GLWStreamingLoadOp {
    __device__ __forceinline__ int32_t operator()(const int32_t* address,
                                                   size_t,
                                                   const GLSModConst&) const {
        return __ldcs(address);
    }
};

struct GLWPlaneStoreOp {
    int32_t* base;
    size_t row_stride;
    bool streaming;

    __device__ __forceinline__ void operator()(int row,
                                                int,
                                                int,
                                                int32_t value,
                                                const GLSModConst&) const {
        int32_t* const at = base + static_cast<size_t>(row) * row_stride;
        if (streaming) __stcs(at, value);
        else *at = value;
    }
};

template <int STRIDE>
struct GLWSharedStoreOp {
    int32_t* shared;
    int lane;

    __device__ __forceinline__ void operator()(int row,
                                                int,
                                                int,
                                                int32_t value,
                                                const GLSModConst&) const {
        shared[row * STRIDE + lane] = value;
    }
};

// Forward launch scalars already include n_mont.
template <bool Finish>
__device__ __forceinline__ void w_affine_accumulate(int32_t (&v)[kElems],
    const GLAffineRescalePlane& affine, size_t off, size_t stride, int g, const GLSModConst& c) {
    for (unsigned term = 0; term < affine.terms; ++term) {
        const int32_t* source = affine.sources[term] + off;
        const int32_t scalar = affine.scalars[term];
#pragma unroll
        for (int t = 0; t < kElems; ++t) {
            const int row = Finish ? (((t < 8 ? 256 : 128) - g - 16 * (t & 7)) & 255) : g + 16 * t;
            v[t] = cnorm(v[t] + smul(__ldcs(source + static_cast<size_t>(row) * stride),
                scalar, c.q, c.q_inv), c.q);
        }
    }
}

template <int FINISH>
using WForwardEpilogue = std::conditional_t<FINISH == 4, GLAffineRescalePlane, GLModDownEpilogue>;
template <int PRODUCT>
using WInputDescriptor = std::conditional_t<PRODUCT == 2, GLAffineRescalePlane, GLWProductSource>;

template <int FINISH>
struct GLWForwardStoreOp {
    static_assert(FINISH == 2 || FINISH == 4 || FINISH == 5, "W finish mode");
    int32_t* base;
    size_t row_stride;
    std::conditional_t<FINISH == 4, const GLAffineRescalePlane&, GLModDownEpilogue> finish;
    size_t off;

    // Centered addends sum within (-q, q), so 31-bit primes need only int32.
    __device__ __forceinline__ void affine_finish(int32_t (&v)[kElems], int g,
                                                 const GLSModConst& c) const {
#pragma unroll
        for (int t = 0; t < kElems; ++t)
            v[t] = gl_moddown_finish(0, center_lazy(static_cast<uint32_t>(v[t]),
                static_cast<uint32_t>(c.q)), finish.constant, finish.m_mont, finish.n_mont, c.q, c.q_inv);
        w_affine_accumulate<true>(v, finish, off, row_stride, g, c);
#pragma unroll
        for (int t = 0; t < kElems; ++t) {
            const int row = ((t < 8 ? 256 : 128) - g - 16 * (t & 7)) & 255;
            finish.out[off + static_cast<size_t>(row) * row_stride] = v[t];
        }
    }

    __device__ __forceinline__ void operator()(int row,
                                                int,
                                                int,
                                                int32_t value,
                                                const GLSModConst& c) const {
        if (finish.out == nullptr) {
            base[static_cast<size_t>(row) * row_stride] = value;
            return;
        }
        const size_t at = off + static_cast<size_t>(row) * row_stride;
        const int32_t result = gl_moddown_finish(FINISH == 5 ? __ldcs(finish.acc + at) : 0, value,
            finish.n_mont != 0 ? finish.out[at] : 0, finish.m_mont, finish.n_mont, c.q, c.q_inv);
        if constexpr (FINISH == 5) {
            if (finish.output) gl_moddown_output<false>(*finish.output, at, result,
                static_cast<size_t>(*finish.output->y_index) * finish.output->slice_elems);
            else finish.out[at] = result;
        } else finish.out[at] = result;
    }
};

template <bool INVERSE, int SHARED_STRIDE, bool REUSE_SHARED>
__device__ __forceinline__ int32_t rader256_convolution(
    int32_t (&v)[kElems],
    int32_t c0,
    int32_t* shared,
    const GLRaderTables& rt,
    int j,
    int g,
    const GLSModConst& c) {
    const int32_t q = c.q;
    const GLShoup* __restrict__ Tf_shoup = rt.conv_fwd_shoup;
    const GLShoup* __restrict__ Ti_shoup = rt.conv_inv_shoup;
    const GLShoup* __restrict__ Kh_shoup =
        INVERSE ? rt.khat_inv_shoup : rt.khat_fwd_shoup;

    ct_length16_stride_shoup31(v, Tf_shoup, static_cast<uint32_t>(q));

    if constexpr (REUSE_SHARED) {
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < kElems; ++t) {
        shared[(g + 16 * t) * SHARED_STRIDE + j] = v[t];
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        v[e] = shared[(16 * g + e) * SHARED_STRIDE + j];
    }

    ct_length16_block_shoup31(
        v, Tf_shoup, g, static_cast<uint32_t>(q));
    int32_t eval_sum = 0;
    if (g == 0) {
        uint32_t value = static_cast<uint32_t>(v[0]);
        if constexpr (INVERSE) {
            value = shoup_mul_lazy(
                value, rt.inv_p_shoup, static_cast<uint32_t>(q));
            eval_sum = static_cast<int32_t>(value);
        }
        value = shoup_mul_lazy(
            value, rt.neg_inv_conv_len_shoup, static_cast<uint32_t>(q));
        if constexpr (!INVERSE) {
            value = csub(value, static_cast<uint32_t>(q)) +
                csub(static_cast<uint32_t>(c0),
                             static_cast<uint32_t>(q));
        }
        v[0] = static_cast<int32_t>(value);
    }
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        const int row = 16 * g + e;
        if (row != 0) {
            v[e] = static_cast<int32_t>(shoup_mul_lazy(
                static_cast<uint32_t>(v[e]), shoup_ldg_even(Kh_shoup + 16 * g, e),
                static_cast<uint32_t>(q)));
        }
    }
    gs_length16_block_shoup31(v, Ti_shoup, g, static_cast<uint32_t>(q));

    __syncthreads();
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        shared[(16 * g + e) * SHARED_STRIDE + j] = v[e];
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < kElems; ++t) {
        v[t] = shared[(g + 16 * t) * SHARED_STRIDE + j];
    }

    if constexpr (REUSE_SHARED) {
        __syncthreads();
    }

    gs_length16_stride_first3_shoup31(
        v, Ti_shoup, static_cast<uint32_t>(q));
#pragma unroll
    for (int t0 = 0; t0 < 8; ++t0) {
        gs_shoup(
            v[t0], v[t0 + 8], GLShoup{},
            static_cast<uint32_t>(q), true);
    }
    return eval_sum;
}

template <int SHARED_STRIDE,
          bool REUSE_SHARED,
          class LoadOp,
          class StoreOp>
__device__ __forceinline__ void rader256_forward_apply(
    const int32_t* base,
    size_t input_stride,
    int32_t* shared,
    const GLRaderTables& rt,
    int j,
    int g,
    const GLSModConst& c,
    const LoadOp& load,
    const StoreOp& store) {
    int32_t v[kElems];
    asm("" : "+l"(base));  // keeps base + 4 n src one wide multiply-add per row
#pragma unroll
    for (int t = 0; t < kElems; ++t) {
        // gen_pow[128] = 3^128 = -1 = 256 mod 257: the one row past phi.
        const uint32_t row_offset = g_ntt_cmem.gen_pow[g + 16 * t] * static_cast<uint32_t>(input_stride);
        v[t] = (t == 8 && g == 0) ? 0 : load(base + row_offset, row_offset, c);
        // X-forward butterflies produce [-q, q); sign correction alone gives canonical residues.
        v[t] = from_centered(v[t], c.q);
    }
    const int32_t c0 = from_centered((g == 0) ? load(base, 0, c) : 0, c.q);
    (void)rader256_convolution<false, SHARED_STRIDE, REUSE_SHARED>(v, c0, shared, rt, j, g, c);
    if constexpr (std::is_same_v<StoreOp, GLWForwardStoreOp<4>>) {
        if (store.finish.out != nullptr) {
            store.affine_finish(v, g, c);
            return;
        }
    }
#pragma unroll
    for (int t0 = 0; t0 < 8; ++t0) {
        const int bb = g + 16 * t0;
        const int32_t sum = center_lazy(static_cast<uint32_t>(v[t0]), c.q);
        const int32_t product = center_lazy(static_cast<uint32_t>(v[t0 + 8]), c.q);
        store((bb == 0) ? 0 : (kPhi - bb), t0, 0, sum, c);
        store((bb == 0) ? 128 : (128 - bb), t0, 1, product, c);
    }
}

// A PAIR block combines (re, im) in shared memory into u = re + i im, v = re - i im.
template <int FINISH = 0, int SLICE_LANES = kLanes,
          size_t CAPACITY = kMaxPlanesPerLaunch,
          int SHARED_STRIDE = SLICE_LANES, bool PAIR = false>
__global__ __launch_bounds__(16 * SLICE_LANES * (PAIR ? 2 : 1),
                            (PAIR ? 2 : SLICE_LANES == kLanes ? 2 :
                             (SLICE_LANES == 16 ? 4 : 8)))
void rader256_fwd_kernel(
    __grid_constant__ const GLArray<GLPlaneRef, CAPACITY> batch,
    __grid_constant__ const GLArray<
        WForwardEpilogue<FINISH>, FINISH == 0 ? 0 : CAPACITY> fin,
    const GLLimbTables* __restrict__ limbs) {
    GL_GRID_DEPENDENCY_WAIT();
    constexpr int n = 128;
    static_assert(SHARED_STRIDE >= SLICE_LANES, "shared stride covers lanes");
    static_assert(!PAIR || FINISH == 1, "a pair finishes with the ModDown epilogue");
    __shared__ int32_t S[PAIR ? 2 : 1][kPhi][SHARED_STRIDE];

    const unsigned part = PAIR ? threadIdx.x / (16 * SLICE_LANES) : 0u;
    const unsigned local = threadIdx.x - part * (16 * SLICE_LANES);
    const GLPlaneRef pr = batch[PAIR ? 2 * blockIdx.z + part : blockIdx.z];
    const GLLimbTables& lt = limbs[pr.limb];
    const int j = static_cast<int>(local % SLICE_LANES);
    const int g = static_cast<int>(local / SLICE_LANES);
    constexpr size_t x_blocks = n / SLICE_LANES;
    const size_t off = (static_cast<size_t>(blockIdx.x) / x_blocks) * (static_cast<size_t>(kPhi) * n) +
        (static_cast<size_t>(blockIdx.x) % x_blocks) * SLICE_LANES + j;
    int32_t* const base = pr.ptr + off;
    // In-place rescale leaves survivor planes cold: prefetch one sector per eight lanes while the correction transform
    // runs.
    if constexpr (FINISH == 2) {
        const int32_t* output = fin[blockIdx.z].out;
        if (output != nullptr && (j & 7) == 0) {
#pragma unroll
            for (int t = 0; t < kElems; ++t)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(
                    output + off + static_cast<size_t>(g + 16 * t) * n));
        }
    }
    const GLWStreamingLoadOp load{};

    if constexpr (PAIR) {
        const GLWSharedStoreOp<SHARED_STRIDE> store{&S[part][0][0], j};
        rader256_forward_apply<SHARED_STRIDE, true>(
            base, static_cast<size_t>(n), &S[part][0][0], lt.rader,
            j, g, lt.smod, load, store);

        __syncthreads();
        // Every epilogue input loads before the first store.
        const int32_t q = lt.smod.q;
        const uint32_t qi = lt.smod.q_inv;
        const GLModDownEpilogue f = fin[2 * blockIdx.z + part];
        int32_t acc[16], old[16];
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const size_t at = off + static_cast<size_t>(g + 16 * t) * n;
            acc[t] = __ldcs(f.acc + at);
            old[t] = f.out[at];
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int row = g + 16 * t;
            const int32_t re = S[0][row][j];
            const int32_t rooted_im = smul(S[1][row][j], lt.i_root, q, qi);
            const int32_t value = cnorm(part == 0 ? re + rooted_im : re - rooted_im, q);
            f.out[off + static_cast<size_t>(row) * n] =
                gl_moddown_finish(acc[t], value, old[t], f.m_mont, f.n_mont, q, qi);
        }
    } else if constexpr (FINISH == 0) {
        const GLWPlaneStoreOp store{base, static_cast<size_t>(n), false};
        rader256_forward_apply<SHARED_STRIDE, false>(
            base, n, &S[0][0][0], lt.rader, j, g, lt.smod, load, store);
    } else {
        const GLWForwardStoreOp<FINISH> store{
            base, static_cast<size_t>(n), fin[blockIdx.z], off};
        rader256_forward_apply<SHARED_STRIDE, false>(
            base, n, &S[0][0][0], lt.rader, j, g, lt.smod, load, store);
    }
}

template <int SLICE_LANES = kLanes, int PRODUCT = 0, size_t CAPACITY = kMaxPlanesPerLaunch,
          int SHARED_STRIDE = SLICE_LANES>
__global__ __launch_bounds__(16 * SLICE_LANES,
                            (SLICE_LANES == kLanes ? 2 :
                             (SLICE_LANES == 16 ? 4 : 8)))
void rader256_inv_kernel(
    __grid_constant__ const GLArray<GLPlaneRef, CAPACITY> batch,
    __grid_constant__ const GLArray<
        WInputDescriptor<PRODUCT>, PRODUCT == 0 ? 0 : CAPACITY> products,
    uint32_t rhs_y_mask,
    const GLLimbTables* __restrict__ limbs) {
    GL_GRID_DEPENDENCY_WAIT();
    constexpr int n = 128;
    static_assert(SHARED_STRIDE >= SLICE_LANES, "shared stride covers lanes");
    __shared__ int32_t S[kPhi][SHARED_STRIDE];
    __shared__ int32_t s_eval_at_one[SLICE_LANES];

    const GLPlaneRef pr = batch[blockIdx.z];
    const GLLimbTables& lt = limbs[pr.limb];
    const GLRaderTables rt = lt.rader;
    const GLSModConst c = lt.smod;
    const int32_t q = c.q;
    const uint32_t qi = c.q_inv;

    const int j = static_cast<int>(threadIdx.x % SLICE_LANES);
    const int g = static_cast<int>(threadIdx.x / SLICE_LANES);
    constexpr size_t x_blocks = n / SLICE_LANES;
    const size_t plane_off = (static_cast<size_t>(blockIdx.x) / x_blocks) * (static_cast<size_t>(kPhi) * n) +
        (static_cast<size_t>(blockIdx.x) % x_blocks) * SLICE_LANES + j;
    const int32_t* const base = (pr.input ? pr.input : pr.ptr) + plane_off;
    int32_t* const obase = pr.ptr + plane_off;

    int32_t v[kElems];
    const size_t rhs_shift = PRODUCT == 1
        ? ((blockIdx.x / x_blocks) & ~rhs_y_mask) * (static_cast<size_t>(kPhi) * n) : 0;

    if constexpr (PRODUCT == 2) {
        const auto& affine = products[blockIdx.z];
#pragma unroll
        for (int t = 0; t < kElems; ++t) v[t] = affine.constant;
        w_affine_accumulate<false>(v, affine, plane_off, n, g, c);
    }
#pragma unroll
    for (int t = 0; t < kElems; ++t) {
        if constexpr (PRODUCT == 1) {
            const GLWProductSource& pp = products[blockIdx.z];
            const size_t o = plane_off + static_cast<size_t>(g) * n + 16 * t * n;
            v[t] = smul(pp.lhs[o], pp.rhs[o - rhs_shift], q, qi);
        } else if constexpr (PRODUCT == 0) {
            v[t] = __ldcs(base + static_cast<size_t>(g) * n + 16 * t * n);
        }
    }
    if constexpr (PRODUCT == 1) {
        const int32_t factor = products[blockIdx.z].factor_mont;
        if (factor != c.one_mont)
#pragma unroll
            for (int t = 0; t < kElems; ++t) v[t] = smul(v[t], factor, q, qi);
    }
#pragma unroll
    for (int t = 0; t < kElems; ++t) {
        v[t] = from_centered(v[t], q);
    }
    const int32_t eval_sum =
        rader256_convolution<true, SHARED_STRIDE, false>(
            v, 0, &S[0][0], rt, j, g, c);

    if (g == 0) {
        const uint32_t x = csub(
            static_cast<uint32_t>(v[8]), static_cast<uint32_t>(q));
        s_eval_at_one[j] = static_cast<int32_t>(
            x == 0 ? 0U : static_cast<uint32_t>(q) - x);
    }
    __syncthreads();
    const int32_t ea = s_eval_at_one[j];

#pragma unroll
    for (int t = 0; t < kElems; ++t) {
        const int i = g + 16 * t;
        if (t == 8 && g == 0) {
            // Canonical addends sum below 2q; the store's centering reduces once.
            const uint32_t sum = static_cast<uint32_t>(ea) +
                csub(static_cast<uint32_t>(eval_sum), static_cast<uint32_t>(q));
            *obase = center_lazy(sum, static_cast<uint32_t>(q));
        } else {
            const int dst = g_ntt_cmem.inv_gen_pow[i];
            const uint32_t sum = csub(static_cast<uint32_t>(v[t]),
                                             static_cast<uint32_t>(q)) + static_cast<uint32_t>(ea);
            obase[static_cast<size_t>(dst) * n] =
                center_lazy(sum, static_cast<uint32_t>(q));
        }
    }
}
#endif
