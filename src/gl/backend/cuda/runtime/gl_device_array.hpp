#ifndef CUDA_GL_DEVICE_ARRAY_HPP
#define CUDA_GL_DEVICE_ARRAY_HPP

#include <cstddef>

#if defined(__CUDACC__)
#define GL_ARRAY_HD __host__ __device__
#else
#define GL_ARRAY_HD
#endif

namespace cuda_gl {

template <class T, size_t N>
struct GLArray {
    T elems[N];
    GL_ARRAY_HD T& operator[](size_t i) { return elems[i]; }
    GL_ARRAY_HD const T& operator[](size_t i) const { return elems[i]; }
    GL_ARRAY_HD T* data() { return elems; }
    GL_ARRAY_HD const T* data() const { return elems; }
    GL_ARRAY_HD T* begin() { return elems; }
    GL_ARRAY_HD const T* begin() const { return elems; }
    GL_ARRAY_HD T* end() { return elems + N; }
    GL_ARRAY_HD const T* end() const { return elems + N; }
    GL_ARRAY_HD static constexpr size_t size() { return N; }
};

template <class T>
struct GLArray<T, 0> {
    GL_ARRAY_HD T* data() { return nullptr; }
    GL_ARRAY_HD const T* data() const { return nullptr; }
    GL_ARRAY_HD T* begin() { return nullptr; }
    GL_ARRAY_HD const T* begin() const { return nullptr; }
    GL_ARRAY_HD T* end() { return nullptr; }
    GL_ARRAY_HD const T* end() const { return nullptr; }
    GL_ARRAY_HD static constexpr size_t size() { return 0; }
};

}  // namespace cuda_gl

#endif  // CUDA_GL_DEVICE_ARRAY_HPP
