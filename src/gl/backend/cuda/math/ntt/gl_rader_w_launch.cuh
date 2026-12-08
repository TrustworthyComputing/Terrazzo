#pragma once

template <int LANES>
dim3 w_grid(size_t n, size_t y_extent, size_t count) {
    return dim3(static_cast<unsigned>((n / LANES) * y_extent), 1,
                static_cast<unsigned>(count));
}

template <int FINISH, int LANES, size_t CAPACITY, int STRIDE, bool PAIR = false>
void launch_w_forward(std::span<const GLPlaneRef> planes, cudaStream_t stream,
                      const GLNTTTables& tables,
                      size_t y_extent, const WForwardEpilogue<FINISH>* finish = nullptr) {
    static_assert(!PAIR || CAPACITY % 2 == 0, "pairs stay in one batch");
    const auto* limbs = tables.device_limb_tables();
    size_t base = 0;
    gl_device_for_each_batch<GLPlaneRef, CAPACITY>(planes,
        [&](const auto& batch, int count) {
            GLArray<WForwardEpilogue<FINISH>, FINISH == 0 ? 0 : CAPACITY> fin{};
            if constexpr (FINISH != 0) std::copy_n(finish + base, count, fin.begin());
            base += count;
            const dim3 grid = w_grid<LANES>(tables.n(), y_extent, PAIR ? count / 2 : count);
            rader256_fwd_kernel<FINISH, LANES, CAPACITY, STRIDE, PAIR><<<grid, 16 * LANES * (PAIR ? 2 : 1), 0, stream>>>(batch, fin, limbs);
            GL_CUDA_CHECK_LAST();
        });
}

template <int LANES, size_t CAPACITY, int STRIDE, int PRODUCT = 0>
void launch_w_inverse(const GLNTTLaunch& launch, const GLNTTTables& tables, size_t y_extent,
                      const WInputDescriptor<PRODUCT>* sources = nullptr, uint32_t rhs_y_mask = ~uint32_t{0}) {
    const auto* limbs = tables.device_limb_tables();
    size_t base = 0;
    gl_device_for_each_batch<GLPlaneRef, CAPACITY>(launch.planes,
        [&](const auto& batch, int count) {
            GLArray<WInputDescriptor<PRODUCT>, PRODUCT ? CAPACITY : 0> product{};
            if constexpr (PRODUCT) std::copy_n(sources + base, count, product.begin());
            const dim3 grid = w_grid<LANES>(tables.n(), y_extent, count);
            rader256_inv_kernel<LANES, PRODUCT, CAPACITY, STRIDE><<<grid, 16 * LANES, 0, launch.stream>>>(
                batch, product, rhs_y_mask, limbs);
            GL_CUDA_CHECK_LAST();
            base += count;
        });
}
