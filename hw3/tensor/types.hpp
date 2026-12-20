#pragma once

#include <cstddef>
#include <cstdint>

enum class dtype_t : uint8_t { Float32 = 1, Float64, Int32 };
enum class device_t : uint8_t { CPU = 1, GPU };
enum class backend_t : uint8_t { SIMD = 1, CUDA, OPENCL };

constexpr size_t num_devices = 2;
constexpr size_t num_backends = 3;

constexpr size_t num_runtime_items = num_devices * num_backends;

using float32_t = float;
using float64_t = double;

#include <string>
#include <vector>
#include <variant>
#include <type_traits>
#include <stdexcept>
using index_t = int64_t;
using coords_t = std::vector<index_t>;
inline std::string to_string(dtype_t t) {
    switch (t) {
    case dtype_t::Float32:
        return "float32";
    case dtype_t::Float64:
        return "float64";
    case dtype_t::Int32:
        return "int32";
    }
    throw std::runtime_error("unknown dtype");
}
inline size_t dtype_size(dtype_t t) {
    switch (t) {
    case dtype_t::Float32:
        return sizeof(float);
    case dtype_t::Float64:
        return sizeof(double);
    case dtype_t::Int32:
        return sizeof(int32_t);
    }
    throw std::runtime_error("unknown dtype");
}
template <typename T>
constexpr dtype_t type_to_dtype() {
    if constexpr (std::is_same_v<T, float>)
        return dtype_t::Float32;
    else if constexpr (std::is_same_v<T, double>)
        return dtype_t::Float64;
    else {
        static_assert(std::is_same_v<T, int32_t>);
        return dtype_t::Int32;
    }
}
