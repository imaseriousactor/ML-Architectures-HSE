#pragma once
#include "tensorimpl.hpp"
#include "../dispatch/type_dispatch.hpp"
#include <initializer_list>
#include <memory>
#include <stdexcept>

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::shared_ptr<TensorImpl> impl) : pImpl_(std::move(impl)) {}
    Tensor(const Tensor &other) = default;
    Tensor &operator=(const Tensor &other) = default;
    bool defined() const { return pImpl_ != nullptr; }
    const TensorProperties &properties() const { return impl().properties(); }
    const Shape &shape() const { return properties().shape(); }
    dtype_t dtype() const { return properties().dtype(); }
    device_t device() const { return properties().device(); }
    bool is_contiguous() const { return properties().is_contiguous(); }
    const TensorImpl &impl() const {
        if (!defined())
            throw std::runtime_error("undefined Tensor");
        return *pImpl_;
    }
    template <typename T>
    static Tensor from_vector(const std::vector<T> &values, const Shape &shape,
                              device_t device = device_t::CPU);
    template <typename T>
    static Tensor from_values(std::initializer_list<T> values, const Shape &shape,
                              dtype_t dtype = type_to_dtype<T>()) {
        if (dtype != type_to_dtype<T>())
            throw std::runtime_error("dtype mismatch");
        return from_vector(std::vector<T>(values), shape);
    }
    static Tensor from_blob(const void *data, const TensorProperties &props);
    static Tensor full(const Shape &shape, dtype_t dtype, device_t device, double value);
    template <typename T>
    std::vector<T> values() const {
        if (dtype() != type_to_dtype<T>())
            throw std::runtime_error("dtype mismatch");
        if (device() == device_t::CPU)
            return std::get<std::vector<T>>(impl().storage());
        return std::get<gpu_math::GPUBuffer<T>>(impl().storage()).store();
    }
    template <typename T>
    T at(const coords_t &coords) const {
        return values<T>().at(properties().layout().idxravel(coords));
    }
    Tensor to(device_t device) const;
    Tensor clone() const;
    Tensor sum() const;
    Tensor matmul(const Tensor &other) const;
    Tensor &add_(const Tensor &other);
    Tensor operator+=(const Tensor &other) { return add_(other); }

private:
    std::shared_ptr<TensorImpl> pImpl_;
};
Tensor operator+(const Tensor &a, const Tensor &b);
Tensor operator-(const Tensor &a, const Tensor &b);
Tensor operator*(const Tensor &a, const Tensor &b);
Tensor operator/(const Tensor &a, const Tensor &b);
