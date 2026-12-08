# The host side (parameters, keys, encoding) and its math; the front API and the CUDA backend are cuda_gl_lib.
add_library(gl_lib ../math/fft.cpp ../math/ntt.cpp encoding/gl_encoding.cpp context/gl_context.cpp
            parameters/gl_device_parameter_generation.cpp parameters/gl_params.cpp)
target_include_directories(gl_lib PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(gl_lib PUBLIC OpenMP::OpenMP_CXX gmp INTERFACE $<LINK_ONLY:cuda_gl_lib>)

add_subdirectory(backend/cuda)
add_subdirectory(ai)
