#ifndef CUDA_GL_DEVICE_MEMORY_HPP
#define CUDA_GL_DEVICE_MEMORY_HPP

#include <cstddef>
#include <functional>
#include <string>
#include <cstdint>
#include <memory>

#include <cuda_runtime_api.h>

namespace cuda_gl {

using GLDeviceBuffer = std::shared_ptr<void>;

// One process pool capped at the free device memory less headroom: a request that does not fit throws instead of
// oversubscribing.
GLDeviceBuffer gl_device_make_buffer(
    std::size_t bytes,
    cudaStream_t stream, bool persistent = false);
GLDeviceBuffer gl_device_upload(const void* host, std::size_t bytes);
GLDeviceBuffer gl_device_upload_persistent(const void* host, std::size_t bytes);
// Pages touched, then registered (much faster than cudaMallocHost on WSL2); pageable if registration fails.
std::shared_ptr<void> gl_device_pinned_host(std::size_t bytes);

// While open on this thread, temporary allocations come from the region, so a captured graph owns no memory.
class GLCaptureRegion {
  public:
    explicit GLCaptureRegion(void* base);
    ~GLCaptureRegion();
    GLCaptureRegion(const GLCaptureRegion&) = delete;
    GLCaptureRegion& operator=(const GLCaptureRegion&) = delete;

    std::size_t high_water() const;

    struct State;

  private:
    std::shared_ptr<State> state_;
};

class GLGraph {
  public:
    GLGraph() = default;
    GLGraph(const GLGraph&) = delete;
    GLGraph& operator=(const GLGraph&) = delete;
    ~GLGraph();
    void capture(const std::function<void()>& body, std::size_t probe_bytes);
    bool capture_programmatic(const std::function<void()>& body, GLDeviceBuffer region, std::size_t bytes);
    void launch() const;
    std::size_t needed_bytes() const { return bytes_; }

  private:
    void instantiate(cudaGraph_t graph, bool programmatic);
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    GLDeviceBuffer region_;
    std::size_t bytes_ = 0;
};

// Decimal MB or GB.
std::string gl_device_memory_size(std::uint64_t bytes);

struct GLMemoryPoolSnapshot {
    bool supported = false;
    std::size_t cap_bytes = 0;
    std::size_t reserved_bytes = 0;
    std::size_t reserved_high_bytes = 0;
    std::size_t used_bytes = 0;
    std::size_t used_high_bytes = 0;
    std::size_t graph_reserved_bytes = 0;
};

[[nodiscard]] GLMemoryPoolSnapshot
gl_device_memory_pool_snapshot();

void gl_device_reset_memory_high_water();

}

#endif
