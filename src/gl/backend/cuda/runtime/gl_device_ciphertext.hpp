#ifndef CUDA_GL_DEVICE_CIPHERTEXT_HPP
#define CUDA_GL_DEVICE_CIPHERTEXT_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime_api.h>

#include "gl/ciphertext/gl_ciphertext.hpp"
#include "runtime/gl_device_memory.hpp"
#include "math/ntt/ntt_tables.hpp"

namespace cuda_gl {

struct GLPlaneUpload {
    const GLPoly3D* source = nullptr;
    size_t part = 0;
    int32_t* destination = nullptr;
    GLHostMont mont{};
};

struct GLPlaneDownload {
    const int32_t* source = nullptr;
    GLPoly3D* destination = nullptr;
    size_t part = 0;
    GLHostMont mont{};
};

struct GLYSliceDownload {
    const int32_t* source = nullptr;
    GLPoly2D* destination = nullptr;
    GLHostMont mont{};
};

// Planes are Y-major, (y * phi + w) * n + x; host staging is YXW.
void gl_device_upload_planes_u32(const std::vector<GLPlaneUpload>& jobs);

void gl_device_download_planes_u32(const std::vector<GLPlaneDownload>& jobs);

void gl_device_download_y_slices_u32(const std::vector<GLYSliceDownload>& jobs);

class GLDevicePoly3D {
  public:
    static constexpr size_t kPartCount = 2;

    GLDevicePoly3D(size_t n,
                size_t phi,
                size_t limb_count,
                size_t y_extent);

    ~GLDevicePoly3D() = default;

    GLDevicePoly3D(const GLDevicePoly3D&) = delete;
    GLDevicePoly3D& operator=(const GLDevicePoly3D&) = delete;

    size_t n() const { return n_; }
    size_t phi() const { return phi_; }
    size_t y_extent() const { return y_extent_; }
    bool is_tile() const { return y_extent_ != n_; }
    size_t limb_count() const { return limb_count_; }
    size_t plane_elems() const { return phi_ * n_ * y_extent_; }
    size_t plane_bytes() const { return plane_elems() * sizeof(int32_t); }

    static size_t plane_index(size_t limb, size_t part) { return limb * kPartCount + part; }

    int32_t* plane(size_t limb, size_t part) { return planes_[plane_index(limb, part)]; }
    const int32_t* plane(size_t limb, size_t part) const {
        return planes_[plane_index(limb, part)];
    }
    const std::vector<GLDeviceBuffer>& plane_owners() const {
        return plane_owners_;
    }

    void truncate_limb_count(size_t new_limb_count);

    // New limbs go at limb `at` (default: the end).
    void append_limb_count(size_t new_limb_count, size_t at = ~size_t{0});

    void compact_keeping_tail(size_t prefix_limbs, size_t tail_limbs);

    std::unique_ptr<GLDevicePoly3D> y_tile_view(size_t y, size_t extent) const;

  private:
    size_t n_ = 0;
    size_t phi_ = 0;
    size_t y_extent_ = 0;
    size_t limb_count_ = 0;
    std::vector<int32_t*> planes_;
    std::vector<GLDeviceBuffer> plane_owners_;
};

}

#endif
