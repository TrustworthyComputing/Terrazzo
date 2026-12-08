#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include "runtime/gl_device_array.hpp"

namespace cuda_gl {

inline int gl_device_plane_blocks(size_t count) {
    const size_t per_thread = count <= 8 * 256 * 256 ? 8 : 1;
    const size_t block_elems = 256 * per_thread;
    return static_cast<int>(std::min((count + block_elems - 1) / block_elems, size_t{512}));
}

inline unsigned gl_device_blocks(size_t count, size_t cap = ~size_t{0}) {
    return static_cast<unsigned>(std::min((count + 255) / 256, cap));
}

template <typename Plane, size_t Capacity, typename Launch>
void gl_device_for_each_batch(std::span<const Plane> planes, Launch launch, size_t group = 1) {
    for (size_t base = 0; base < planes.size(); base += Capacity / group * group) {
        const size_t take = std::min(Capacity / group * group, planes.size() - base);
        GLArray<Plane, Capacity> batch{};
        std::copy_n(planes.begin() + base, take, batch.begin());
        launch(batch, static_cast<int>(take));
    }
}

}  // namespace cuda_gl
