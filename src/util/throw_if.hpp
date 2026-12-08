#ifndef UTIL_THROW_IF_HPP
#define UTIL_THROW_IF_HPP

#include <stdexcept>

template <class Exception = std::invalid_argument>
inline void throw_if(bool condition, const char* message) {
    if (condition) {
        throw Exception(message);
    }
}

#endif  // UTIL_THROW_IF_HPP
