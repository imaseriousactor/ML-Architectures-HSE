#pragma once

#include "../tensor/types.hpp"

#include <cstdint>
#include <stdexcept>
#include <type_traits>

template <typename T>
consteval dtype_t to_dtype() {
    return type_to_dtype<T>();
}

template <typename... DataTypes, typename F>
void for_each_data_type(F lambda) {
    (lambda.template operator()<DataTypes>(), ...);
}

template <typename Op>
void for_dtype(dtype_t type, const Op &op) {
    switch (type) {
    case dtype_t::Float32:
        op.template operator()<float>();
        break;
    case dtype_t::Float64:
        op.template operator()<double>();
        break;
    case dtype_t::Int32:
        op.template operator()<int32_t>();
        break;
    default:
        throw std::runtime_error("unknown dtype");
    }
}

#define DISPATCH_CASE(type_enum, type, ...)                                 \
    case type_enum: {                                                       \
        using scalar_t = type;                                              \
        return (__VA_ARGS__)();                                             \
    }

#define DISPATCH_SWITCH(type_enum, ...)                                     \
    ([&]() {                                                                \
        switch (type_enum) {                                                \
            __VA_ARGS__                                                     \
            default:                                                        \
                throw std::runtime_error("unknown dtype");                  \
        }                                                                   \
    }())

#define DISPATCH_CASE_ALL_TYPES(...)                                        \
    DISPATCH_CASE(dtype_t::Float32, float, __VA_ARGS__)                     \
    DISPATCH_CASE(dtype_t::Float64, double, __VA_ARGS__)                    \
    DISPATCH_CASE(dtype_t::Int32, int32_t, __VA_ARGS__)

#define DISPATCH_TYPE(TYPE, ...)                                            \
    DISPATCH_SWITCH(TYPE, DISPATCH_CASE_ALL_TYPES(__VA_ARGS__))
