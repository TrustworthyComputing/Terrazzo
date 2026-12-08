#pragma once

#include <stdexcept>

namespace cuda_gl {

template <typename Error = std::invalid_argument>
inline void gl_device_require(bool valid, const char* message) {
    if (!valid) throw Error(message);
}

}  // namespace cuda_gl
