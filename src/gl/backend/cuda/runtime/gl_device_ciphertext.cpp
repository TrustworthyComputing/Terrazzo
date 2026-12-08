#include "runtime/gl_device_require.hpp"
#include "runtime/gl_device_ciphertext.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "runtime/cuda_check.cuh"
#include "runtime/gl_device_plane_ops.hpp"

namespace cuda_gl {

namespace {

constexpr size_t kTransferRing = 2;
// Thread-local buffers intentionally outlive CUDA context teardown.
int32_t* plane_staging(size_t elems, size_t slot) {
    static thread_local std::array<int32_t*, kTransferRing> buffers{};
    static thread_local std::array<size_t, kTransferRing> capacities{};
    static thread_local std::array<bool, kTransferRing> pinned{};
    int32_t*& buffer = buffers[slot];
    size_t& capacity = capacities[slot];
    if (buffer != nullptr && capacity >= elems) {
        return buffer;
    }
    if (buffer != nullptr) {
        if (pinned[slot]) GL_CUDA_CHECK(cudaFreeHost(buffer));
        else delete[] buffer;
    }
    buffer = nullptr;
    void* host = nullptr;
    if (cudaHostAlloc(&host, elems * sizeof(int32_t), cudaHostAllocDefault) ==
        cudaSuccess) {
        buffer = static_cast<int32_t*>(host);
        pinned[slot] = true;
    } else {
        cudaGetLastError();
        buffer = new int32_t[elems];
        pinned[slot] = false;
    }
    capacity = elems;
    return buffer;
}

const std::array<cudaEvent_t, kTransferRing>& transfer_events() {
    static thread_local std::array<cudaEvent_t, kTransferRing> events{};
    if (events[0] == nullptr)
        for (cudaEvent_t& event : events) GL_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return events;
}

void stage_transfer(const GLPlaneUpload& job, int32_t* staging, size_t) {
    const GLPoly3D& source = *job.source;
    const size_t slice_words = source.n * source.phi_p;
    #pragma omp parallel for
    for (size_t y = 0; y < source.n; ++y) {
        std::memcpy(staging + y * slice_words, (job.part == 0 ? source.u_slices[y] : source.v_slices[y]).data.data(),
                    slice_words * sizeof(uint32_t));
    }
}

void stage_transfer(const GLPlaneDownload& job, int32_t* staging, size_t) {
    GLPoly3D& destination = *job.destination;
    const size_t slice_words = destination.n * destination.phi_p;
    #pragma omp parallel for
    for (size_t y = 0; y < destination.n; ++y) {
        std::memcpy((job.part == 0 ? destination.u_slices[y] : destination.v_slices[y]).data.data(),
                    staging + y * slice_words, slice_words * sizeof(uint32_t));
    }
}

void stage_transfer(const GLYSliceDownload& job,
                    int32_t* staging,
                    size_t words) {
    std::copy_n(reinterpret_cast<const uint32_t*>(staging), words,
                job.destination->data.data());
}

void launch_transfer(const GLPlaneUpload& job, int32_t* scratch, size_t n, size_t phi, size_t y_count) {
    gl_device_transfer_transpose(true, scratch, job.destination, n, phi, y_count, job.mont.q);
}

template <class Download>
void launch_transfer(const Download& job, int32_t* scratch, size_t n, size_t phi, size_t y_count) {
    gl_device_transfer_transpose(false, job.source, scratch, n, phi, y_count, job.mont.q);
}

template <bool Upload, typename Job>
void transfer(const std::vector<Job>& jobs, size_t n, size_t phi, size_t y_count) {
    if (jobs.empty()) return;
    const cudaStream_t active = cudaStreamPerThread;
    const size_t words = n * phi * y_count, bytes = words * sizeof(int32_t);
    const GLDeviceBuffer scratch_owner = gl_device_make_buffer(bytes, active);
    int32_t* const scratch = static_cast<int32_t*>(scratch_owner.get());
    const auto& events = transfer_events();
    std::array<const Job*, kTransferRing> pending{};
    try {
        for (size_t index = 0; index < jobs.size(); ++index) {
            const size_t slot = index % kTransferRing;
            int32_t* staging = plane_staging(words, slot);
            if constexpr (Upload) {
                if (index >= kTransferRing) {
                    GL_CUDA_CHECK(cudaEventSynchronize(events[slot]));
                }
                stage_transfer(jobs[index], staging, words);
                GL_CUDA_CHECK(cudaMemcpyAsync(
                    scratch, staging, bytes,
                    cudaMemcpyHostToDevice, active));
                GL_CUDA_CHECK(cudaEventRecord(events[slot], active));
                launch_transfer(jobs[index], scratch, n, phi, y_count);
            } else {
                if (pending[slot] != nullptr) {
                    GL_CUDA_CHECK(cudaEventSynchronize(events[slot]));
                    stage_transfer(*pending[slot], staging, words);
                }
                launch_transfer(jobs[index], scratch, n, phi, y_count);
                GL_CUDA_CHECK(cudaMemcpyAsync(
                    staging, scratch, bytes,
                    cudaMemcpyDeviceToHost, active));
                GL_CUDA_CHECK(cudaEventRecord(events[slot], active));
                pending[slot] = &jobs[index];
            }
            GL_CUDA_CHECK(cudaGetLastError());
        }
        if constexpr (!Upload) {
            for (size_t slot = 0; slot < kTransferRing; ++slot) {
                if (pending[slot] == nullptr) continue;
                GL_CUDA_CHECK(cudaEventSynchronize(events[slot]));
                stage_transfer(
                    *pending[slot], plane_staging(words, slot), words);
            }
        }
        GL_CUDA_CHECK(cudaStreamSynchronize(active));
    } catch (...) {
        cudaStreamSynchronize(active);
        throw;
    }
}

}

void gl_device_upload_planes_u32(const std::vector<GLPlaneUpload>& jobs) {
    if (!jobs.empty()) transfer<true>(jobs, jobs[0].source->n, jobs[0].source->phi_p, jobs[0].source->n);
}

void gl_device_download_planes_u32(const std::vector<GLPlaneDownload>& jobs) {
    if (!jobs.empty())
        transfer<false>(jobs, jobs[0].destination->n, jobs[0].destination->phi_p, jobs[0].destination->n);
}

void gl_device_download_y_slices_u32(const std::vector<GLYSliceDownload>& jobs) {
    if (!jobs.empty()) transfer<false>(jobs, jobs[0].destination->n, jobs[0].destination->phi_p, 1);
}

GLDevicePoly3D::GLDevicePoly3D(size_t n,
                               size_t phi,
                               size_t limb_count,
                               size_t y_extent)
    : n_(n),
      phi_(phi),
      y_extent_(y_extent) {
    gl_device_require(y_extent_ != 0 && !(y_extent_ > n_),
        "GLDevicePoly3D: y_extent must be in [1, n]");
    append_limb_count(limb_count);
}

void GLDevicePoly3D::append_limb_count(size_t new_limb_count, size_t at) {
    gl_device_require(!(new_limb_count < limb_count_),
        "GLDevicePoly3D::append_limb_count: cannot shrink a polynomial");
    const size_t add_planes =
        (new_limb_count - limb_count_) * kPartCount;
    if (add_planes == 0) return;
    planes_.reserve(planes_.size() + add_planes);
    plane_owners_.reserve(plane_owners_.size() + add_planes);
    std::vector<GLDeviceBuffer> added;
    added.reserve(add_planes);
    for (size_t limb = limb_count_; limb < new_limb_count; ++limb) {
        const GLDeviceBuffer block = gl_device_make_buffer(2 * plane_bytes(), nullptr);
        added.emplace_back(block, block.get());
        added.emplace_back(block, static_cast<std::byte*>(block.get()) + plane_bytes());
    }
    const size_t first = std::min(at, limb_count_) * kPartCount;
    for (size_t i = 0; i < added.size(); ++i) {
        planes_.insert(planes_.begin() + first + i, static_cast<int32_t*>(added[i].get()));
        plane_owners_.insert(plane_owners_.begin() + first + i, std::move(added[i]));
    }
    limb_count_ = new_limb_count;
}

std::unique_ptr<GLDevicePoly3D> GLDevicePoly3D::y_tile_view(size_t y, size_t extent) const {
    gl_device_require(extent != 0 && !(y + extent > y_extent_),
        "GLDevicePoly3D::y_tile_view: Y slices out of range");
    auto view = std::make_unique<GLDevicePoly3D>(n_, phi_, 0, extent);
    const size_t offset = y * n_ * phi_;
    for (size_t i = 0; i < planes_.size(); ++i) {
        view->planes_.push_back(planes_[i] + offset);
        view->plane_owners_.emplace_back(plane_owners_[i], planes_[i] + offset);
    }
    view->limb_count_ = limb_count_;
    return view;
}

void GLDevicePoly3D::truncate_limb_count(size_t new_limb_count) {
    gl_device_require(!(new_limb_count > limb_count_),
        "GLDevicePoly3D::truncate_limb_count: cannot grow a polynomial");
    compact_keeping_tail(new_limb_count, 0);
}

void GLDevicePoly3D::compact_keeping_tail(size_t prefix_limbs, size_t tail_limbs) {
    gl_device_require(!(prefix_limbs + tail_limbs > limb_count_),
        "GLDevicePoly3D::compact_keeping_tail: prefix + tail exceeds the polynomial");
    const size_t drop_first = prefix_limbs * kPartCount;
    const size_t drop_last = (limb_count_ - tail_limbs) * kPartCount;
    planes_.erase(planes_.begin() + drop_first, planes_.begin() + drop_last);
    plane_owners_.erase(plane_owners_.begin() + drop_first,
                        plane_owners_.begin() + drop_last);
    limb_count_ = prefix_limbs + tail_limbs;
}

}
