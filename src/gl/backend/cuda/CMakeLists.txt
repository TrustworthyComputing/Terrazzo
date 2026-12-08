# No device link step: a __constant__ symbol is visible only inside its own .cu.
file(GLOB_RECURSE CUDA_GL_SOURCES CONFIGURE_DEPENDS *.cu *.cpp)
add_library(cuda_gl_lib STATIC ${CUDA_GL_SOURCES})
target_include_directories(cuda_gl_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cuda_gl_lib PUBLIC CUDA::cudart gl_lib)
# The per-thread default stream, which captured programs need (the legacy one is not capturable).
target_compile_options(cuda_gl_lib PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>)
target_compile_definitions(cuda_gl_lib PUBLIC $<$<COMPILE_LANGUAGE:CXX>:CUDA_API_PER_THREAD_DEFAULT_STREAM>)
