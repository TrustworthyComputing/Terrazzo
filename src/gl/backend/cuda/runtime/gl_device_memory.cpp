#include "runtime/gl_device_memory.hpp"
#include "runtime/cuda_check.cuh"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cuda_gl {

std::string gl_device_memory_size(std::uint64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.2f %s", static_cast<double>(bytes) / (bytes >= 1000000000 ? 1e9 : 1e6),
                  bytes >= 1000000000 ? "GB" : "MB");
    return text;
}
namespace {

struct DeviceMemoryBackend {
    std::mutex mutex;
    cudaMemPool_t pool = nullptr;
    cudaStream_t upload_stream = nullptr;
    int pool_device = -1;
    std::uint64_t cap = 0;
};

// Process lifetime keeps owners valid after their creating context is gone.
DeviceMemoryBackend& backend() {
    static DeviceMemoryBackend* value = new DeviceMemoryBackend;
    return *value;
}

// The free device memory less 0.5 GB headroom for allocations outside the pool.
std::uint64_t pool_cap(std::size_t free_bytes) {
    constexpr std::uint64_t headroom = 500'000'000;
    return free_bytes > headroom ? free_bytes - headroom : 0;
}

cudaError_t pool_for_current(cudaMemPool_t& result) noexcept {
    result = nullptr;
    int device = -1;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;

    DeviceMemoryBackend& state = backend();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.pool) {
        int supported = 0;
        if (cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device) != cudaSuccess ||
            !supported) return cudaErrorNotSupported;
        std::size_t free_bytes = 0, total_bytes = 0;
        status = cudaMemGetInfo(&free_bytes, &total_bytes);
        if (status != cudaSuccess) return status;
        const std::uint64_t cap = pool_cap(free_bytes);
        if (cap == 0) return cudaErrorMemoryAllocation;
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.location = {cudaMemLocationTypeDevice, device};
        props.maxSize = cap;
        status = cudaMemPoolCreate(&state.pool, &props);
        if (status != cudaSuccess) return status;
        // Freed memory stays reserved (regrowth is slow), and a shortfall fails at once.
        std::uint64_t threshold = std::numeric_limits<std::uint64_t>::max();
        int internal_dependencies = 0;
        status = cudaMemPoolSetAttribute(state.pool, cudaMemPoolAttrReleaseThreshold, &threshold);
        if (status == cudaSuccess)
            status = cudaMemPoolSetAttribute(state.pool, cudaMemPoolReuseAllowInternalDependencies,
                                             &internal_dependencies);
        if (status != cudaSuccess) {
            (void)cudaMemPoolDestroy(state.pool);
            state.pool = nullptr;
            return status;
        }
        status = cudaStreamCreateWithFlags(&state.upload_stream, cudaStreamNonBlocking);
        if (status != cudaSuccess) { (void)cudaMemPoolDestroy(state.pool); state.pool = nullptr; return status; }
        state.pool_device = device;
        state.cap = cap;
    }
    if (state.pool_device != device) return cudaErrorInvalidDevice;
    result = state.pool;
    return cudaSuccess;
}

cudaError_t read_pool_statistics(cudaMemPool_t handle, GLMemoryPoolSnapshot& result) noexcept {
    const std::pair<cudaMemPoolAttr, std::size_t*> attributes[] = {
        {cudaMemPoolAttrReservedMemCurrent, &result.reserved_bytes}, {cudaMemPoolAttrUsedMemCurrent, &result.used_bytes},
        {cudaMemPoolAttrReservedMemHigh, &result.reserved_high_bytes}, {cudaMemPoolAttrUsedMemHigh, &result.used_high_bytes}};
    for (const auto& [attribute, value] : attributes)
        if (const cudaError_t status = cudaMemPoolGetAttribute(handle, attribute, value); status != cudaSuccess)
            return status;
    return cudaSuccess;
}

void report_owner_error(cudaError_t status, const char* operation) noexcept {
    if (status != cudaSuccess)
        std::fprintf(stderr, "cuda_gl: CUDA owner %s failed: %s\n", operation, cudaGetErrorString(status));
}

struct BufferDeleter {
    cudaStream_t stream;
    int device;

    void operator()(void* buffer) const noexcept {
        if (buffer == nullptr) return;
        int previous_device = device;
        report_owner_error(cudaGetDevice(&previous_device), "device query");
        if (previous_device != device) report_owner_error(cudaSetDevice(device), "device selection");
        report_owner_error(cudaFreeAsync(buffer, stream), "free");
        if (previous_device != device) report_owner_error(cudaSetDevice(previous_device), "device restoration");
    }
};

}

struct GLCaptureRegion::State {
    std::byte* base = nullptr;
    std::map<std::size_t, std::size_t> free;
    std::size_t end = 0, high_water = 0;
    bool open = true;

    std::size_t take(std::size_t bytes) {
        for (auto it = free.begin(); it != free.end(); ++it) {
            if (it->second < bytes) continue;
            const std::size_t offset = it->first, rest = it->second - bytes;
            free.erase(it);
            if (rest) free.emplace(offset + bytes, rest);
            return offset;
        }
        const std::size_t offset = end;
        end += bytes;
        high_water = std::max(high_water, end);
        return offset;
    }
    void give(std::size_t offset, std::size_t bytes) {
        auto next = free.lower_bound(offset);
        if (next != free.end() && offset + bytes == next->first) {
            bytes += next->second;
            next = free.erase(next);
        }
        if (next != free.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) {
                offset = prev->first;
                bytes += prev->second;
                free.erase(prev);
            }
        }
        if (offset + bytes == end) end = offset;
        else free.emplace(offset, bytes);
    }
};

namespace {
thread_local std::shared_ptr<GLCaptureRegion::State> open_region;
}

GLCaptureRegion::GLCaptureRegion(void* base) : state_(std::make_shared<State>()) {
    if (open_region != nullptr) throw std::logic_error("GLCaptureRegion: regions do not nest");
    state_->base = static_cast<std::byte*>(base);
    open_region = state_;
}

GLCaptureRegion::~GLCaptureRegion() {
    state_->open = false;
    open_region.reset();
}

std::size_t GLCaptureRegion::high_water() const { return state_->high_water; }

GLDeviceBuffer gl_device_make_buffer(
    std::size_t bytes,
    cudaStream_t stream, bool persistent) {
    if (bytes == 0) return {};
    if (open_region != nullptr && !persistent) {
        constexpr std::size_t kAlign = 256;
        const std::size_t size = (bytes + kAlign - 1) / kAlign * kAlign;
        std::shared_ptr<GLCaptureRegion::State> region = open_region;
        const std::size_t offset = region->take(size);
        return GLDeviceBuffer(region->base + offset, [region, offset, size](void*) {
            if (!region->open || open_region != region) return;
            region->give(offset, size);
        });
    }
    const cudaStream_t actual_stream = stream == nullptr ? cudaStreamPerThread : stream;
    cudaMemPool_t handle = nullptr;
    cudaError_t status = pool_for_current(handle);
    if (status != cudaSuccess) throw std::runtime_error(std::string("CUDA pool: ") + cudaGetErrorString(status));
    void* data = nullptr;
    status = cudaMallocFromPoolAsync(&data, bytes, handle, actual_stream);
    if (status == cudaErrorMemoryAllocation && !persistent) {
        // A reservation at the cap can be too fragmented: release the unused reservation once queued frees land, and
        // retry.
        (void)cudaGetLastError();
        if (cudaDeviceSynchronize() == cudaSuccess && cudaMemPoolTrimTo(handle, 0) == cudaSuccess)
            status = cudaMallocFromPoolAsync(&data, bytes, handle, actual_stream);
    }
    if (status != cudaSuccess) {
        (void)cudaGetLastError();
        if (status != cudaErrorMemoryAllocation)
            throw std::runtime_error(std::string("CUDA allocation: ") + cudaGetErrorString(status));
        GLMemoryPoolSnapshot pool;
        (void)read_pool_statistics(handle, pool);
        throw std::runtime_error("cuda_gl: GPU memory exhausted: an allocation of " + gl_device_memory_size(bytes) +
                                 " does not fit the pool (used/reserved " + gl_device_memory_size(pool.used_bytes) + "/" +
                                 gl_device_memory_size(pool.reserved_bytes) + " of " + gl_device_memory_size(backend().cap) + ")");
    }
    return GLDeviceBuffer(data, BufferDeleter{actual_stream, backend().pool_device});
}

GLDeviceBuffer gl_device_upload(const void* host, std::size_t bytes) {
    GLDeviceBuffer owner = gl_device_make_buffer(bytes, nullptr);
    if (bytes) GL_CUDA_CHECK(cudaMemcpy(owner.get(), host, bytes, cudaMemcpyHostToDevice));
    return owner;
}

GLDeviceBuffer gl_device_upload_persistent(const void* host, std::size_t bytes) {
    if (!bytes) return {};
    cudaMemPool_t pool = nullptr;
    GL_CUDA_CHECK(pool_for_current(pool));
    // A host-derived constant: its allocation and upload must not become graph nodes.
    cudaStreamCaptureMode previous = cudaStreamCaptureModeRelaxed;
    GL_CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&previous));
    try {
        const auto stream = backend().upload_stream;
        auto owner = gl_device_make_buffer(bytes, stream, true);
        GL_CUDA_CHECK(cudaMemcpyAsync(owner.get(), host, bytes, cudaMemcpyHostToDevice, stream));
        GL_CUDA_CHECK(cudaStreamSynchronize(stream));
        GL_CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&previous));
        return owner;
    } catch (...) {
        (void)cudaThreadExchangeStreamCaptureMode(&previous);
        throw;
    }
}

std::shared_ptr<void> gl_device_pinned_host(std::size_t bytes) {
    constexpr std::size_t kPage = 4096;
    bytes = (bytes + kPage - 1) / kPage * kPage;
    char* host = static_cast<char*>(std::aligned_alloc(kPage, bytes));
    if (host == nullptr) throw std::bad_alloc();
#pragma omp parallel for schedule(static)
    for (std::size_t page = 0; page < bytes / kPage; ++page) host[page * kPage] = 0;
    const bool pinned = cudaHostRegister(host, bytes, cudaHostRegisterDefault) == cudaSuccess;
    if (!pinned) (void)cudaGetLastError();
    return std::shared_ptr<void>(host, [pinned](void* p) {
        if (pinned) (void)cudaHostUnregister(p);
        std::free(p);
    });
}

GLMemoryPoolSnapshot gl_device_memory_pool_snapshot() {
    GLMemoryPoolSnapshot result;
    cudaMemPool_t handle = nullptr;
    if (pool_for_current(handle) != cudaSuccess) return result;

    if (read_pool_statistics(handle, result) != cudaSuccess) return {};
    result.supported = true;
    result.cap_bytes = static_cast<std::size_t>(backend().cap);
    int device = 0;
    std::uint64_t graph = 0;
    if (cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetGraphMemAttribute(device, cudaGraphMemAttrReservedMemCurrent, &graph) == cudaSuccess)
        result.graph_reserved_bytes = static_cast<std::size_t>(graph);
    return result;
}

void gl_device_reset_memory_high_water() {
    cudaMemPool_t handle = nullptr;
    GL_CUDA_CHECK(pool_for_current(handle));
    std::uint64_t zero = 0;
    GL_CUDA_CHECK(cudaMemPoolSetAttribute(handle, cudaMemPoolAttrUsedMemHigh, &zero));
    GL_CUDA_CHECK(cudaMemPoolSetAttribute(handle, cudaMemPoolAttrReservedMemHigh, &zero));
}

namespace {

std::pair<cudaGraph_t, std::size_t> record(const std::function<void()>& body, void* base) {
    cudaGraph_t graph = nullptr;
    GLCaptureRegion region(base);
    GL_CUDA_CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    try {
        body();
    } catch (...) {
        if (cudaStreamEndCapture(cudaStreamPerThread, &graph) != cudaSuccess) (void)cudaGetLastError();
        if (graph) (void)cudaGraphDestroy(graph);
        throw;
    }
    GL_CUDA_CHECK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    return {graph, region.high_water()};
}

// Kernel-to-kernel edges made programmatic (compute capability 9.0+), so a launch overlaps the previous kernel's
// completion.
void programmatic_edges(cudaGraph_t graph) {
    int device = 0, major = 0;
    GL_CUDA_CHECK(cudaGetDevice(&device));
    GL_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 9) return;
    size_t count = 0;
    GL_CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &count));
    std::vector<cudaGraphNode_t> from(count), to(count);
    std::vector<cudaGraphEdgeData> edges(count);
    GL_CUDA_CHECK(cudaGraphGetEdges(graph, from.data(), to.data(), edges.data(), &count));
    size_t kept = 0;
    for (size_t i = 0; i < count; ++i) {
        cudaGraphNodeType a, b;
        GL_CUDA_CHECK(cudaGraphNodeGetType(from[i], &a));
        GL_CUDA_CHECK(cudaGraphNodeGetType(to[i], &b));
        if (a != cudaGraphNodeTypeKernel || b != cudaGraphNodeTypeKernel || edges[i].type != cudaGraphDependencyTypeDefault)
            continue;
        from[kept] = from[i], to[kept] = to[i], edges[kept++] = edges[i];
    }
    if (!kept) return;
    GL_CUDA_CHECK(cudaGraphRemoveDependencies(graph, from.data(), to.data(), edges.data(), kept));
    for (size_t i = 0; i < kept; ++i) {
        edges[i].type = cudaGraphDependencyTypeProgrammatic;
        edges[i].from_port = cudaGraphKernelNodePortProgrammatic;
    }
    GL_CUDA_CHECK(cudaGraphAddDependencies(graph, from.data(), to.data(), edges.data(), kept));
}

}  // namespace

GLGraph::~GLGraph() {
    if (exec_) {
        (void)cudaStreamSynchronize(cudaStreamPerThread);
        (void)cudaGraphExecDestroy(exec_);
    }
    if (graph_) (void)cudaGraphDestroy(graph_);
}

void GLGraph::instantiate(cudaGraph_t graph, bool programmatic) {
    graph_ = graph;
    if (programmatic) programmatic_edges(graph_);
    GL_CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec_, graph_, cudaGraphInstantiateFlagAutoFreeOnLaunch));
    GL_CUDA_CHECK(cudaGraphUpload(exec_, cudaStreamPerThread));
    GL_CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

void GLGraph::capture(const std::function<void()>& body, std::size_t probe_bytes) {
    {
        const auto probe = gl_device_make_buffer(probe_bytes, cudaStreamPerThread);
        auto [graph, high] = record(body, probe.get());
        (void)cudaGraphDestroy(graph);
        if (high > probe_bytes)
            throw std::runtime_error("graph capture: the body exceeds its " + gl_device_memory_size(probe_bytes) + " probe");
        bytes_ = high;
    }
    cudaMemPool_t pool = nullptr;
    GL_CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    if (pool_for_current(pool) == cudaSuccess) GL_CUDA_CHECK(cudaMemPoolTrimTo(pool, 0));
    region_ = gl_device_make_buffer(bytes_, cudaStreamPerThread);
    auto [graph, high] = record(body, region_.get());
    if (high != bytes_) throw std::runtime_error("graph capture: the second capture changed size");
    instantiate(graph, false);
}

bool GLGraph::capture_programmatic(const std::function<void()>& body, GLDeviceBuffer region,
                                   std::size_t bytes) {
    auto [graph, high] = record(body, region.get());
    bytes_ = high;
    if (high > bytes) {
        (void)cudaGraphDestroy(graph);
        return false;
    }
    region_ = std::move(region);
    instantiate(graph, true);
    return true;
}

void GLGraph::launch() const {
    const cudaStream_t stream = cudaStreamPerThread;
    cudaStreamCaptureStatus status{};
    GL_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusActive) {
        GL_CUDA_CHECK(cudaGraphLaunch(exec_, stream));
        return;
    }
    cudaGraph_t outer = nullptr;
    const cudaGraphNode_t* dependencies = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t count = 0;
    GL_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &outer, &dependencies, &edges, &count));
    cudaGraphNode_t node = nullptr;
    GL_CUDA_CHECK(cudaGraphAddChildGraphNode(&node, outer, dependencies, count, graph_));
    GL_CUDA_CHECK(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
}

}
