#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>
#include "runtime/gl_device_array.hpp"
#include "math/ntt/gl_ntt_plane_args.hpp"

namespace cuda_gl {

constexpr size_t kGlEvalpolyMaxPlanes = 256;

using PartPlane = GLModDownOutput;

struct GLFullYReducePlane {
    const int32_t* src = nullptr;
    int32_t* dst = nullptr;
    int32_t q = 0;
    uint32_t q_inv = 0;
    int32_t r2 = 0;
};

constexpr size_t kReplayTableChunkBytes = 4000;
struct GLReplayTableChunk {
    GLArray<unsigned char, kReplayTableChunkBytes> bytes;
};

void launch_mod1_part(bool ingress, const PartPlane* planes, size_t count, size_t slice_elems,
                      size_t y_extent, const unsigned* y_index);
void launch_reduce_full_y(const GLArray<GLFullYReducePlane, kGlEvalpolyMaxPlanes>& batch,
                          size_t count, size_t slice_elems, size_t y_count);
void launch_mod1_advance_y(unsigned* y_index, unsigned y_extent);
void launch_write_replay_table(const GLReplayTableChunk& chunk, unsigned char* dst, size_t bytes);

}  // namespace cuda_gl
