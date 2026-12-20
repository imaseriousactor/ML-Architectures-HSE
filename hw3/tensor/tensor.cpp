#include "tensor.hpp"
#include "../backend/backend.hpp"
#include "../dispatch/dispatcher.hpp"
#include <algorithm>

template <typename T>
Tensor Tensor::from_vector(const std::vector<T> &values, const Shape &shape, device_t device) {
    if (static_cast<size_t>(shape.numel()) != values.size())
        throw std::runtime_error("size mismatch");
    TensorProperties props(shape, type_to_dtype<T>(), device);
    if (device == device_t::CPU)
        return Tensor(std::make_shared<TensorImpl>(props, values));
    if (device != device_t::GPU)
        throw std::runtime_error("unknown device");
    return Tensor(std::make_shared<TensorImpl>(props, gpu_manager().load_1d(values)));
}

template Tensor Tensor::from_vector(const std::vector<float> &, const Shape &, device_t);
template Tensor Tensor::from_vector(const std::vector<double> &, const Shape &, device_t);
template Tensor Tensor::from_vector(const std::vector<int32_t> &, const Shape &, device_t);
Tensor Tensor::from_blob(const void *data, const TensorProperties &props) {
    if (!props.is_contiguous() || props.offset() != 0)
        throw std::runtime_error("only contiguous storage supported");
    return DISPATCH_TYPE(props.dtype(), [&]() {
        auto n = props.shape().numel();
        auto ptr = static_cast<const scalar_t *>(data);
        if (n && !ptr)
            throw std::runtime_error("null data");
        std::vector<scalar_t> v;
        if (n)
            v.assign(ptr, ptr + n);
        return from_vector(v, props.shape(), props.device());
    });
}

Tensor Tensor::full(const Shape &shape, dtype_t dtype, device_t device, double value) {
    return DISPATCH_TYPE(dtype, [&]() {
        return from_vector(std::vector<scalar_t>(shape.numel(), static_cast<scalar_t>(value)),
                           shape, device);
    });
}

Tensor Tensor::to(device_t device) const {
    if (device == this->device())
        return *this;
    return DISPATCH_TYPE(dtype(), [&]() {
        return from_vector(values<scalar_t>(), shape(), device);
    });
}

Tensor Tensor::clone() const {
    return DISPATCH_TYPE(dtype(), [&]() {
        return from_vector(values<scalar_t>(), shape(), device());
    });
}

static dispatch_key_t key(device_t device) {
    static const bool registered = [] {
        register_cpu();
        register_gpu();
        return true;
    }();
    (void)registered;
    return {device, device == device_t::CPU ? backend_t::SIMD : backend_t::OPENCL};
}

static Tensor binary(const Tensor &a, const Tensor &b, const std::string &name) {
    a.properties().check_compatible(b.properties());
    return Dispatcher::instance().call<Tensor, const Tensor &, const Tensor &>(
        name, key(a.device()), a, b);
}

Tensor operator+(const Tensor &a, const Tensor &b) {
    return binary(a, b, "add");
}

Tensor operator-(const Tensor &a, const Tensor &b) {
    return binary(a, b, "sub");
}

Tensor operator*(const Tensor &a, const Tensor &b) {
    return binary(a, b, "mul");
}

Tensor operator/(const Tensor &a, const Tensor &b) {
    return binary(a, b, "div");
}

Tensor &Tensor::add_(const Tensor &other) {
    *this = *this + other;
    return *this;
}

Tensor Tensor::sum() const {
    return Dispatcher::instance().call<Tensor, const Tensor &>("sum", key(device()), *this);
}

Tensor Tensor::matmul(const Tensor &b) const {
    if (dtype() != b.dtype() || device() != b.device() || shape().rang() != 2 ||
        b.shape().rang() != 2 || shape().dim(1) != b.shape().dim(0))
        throw std::runtime_error("matmul mismatch");
    return Dispatcher::instance().call<Tensor, const Tensor &, const Tensor &>(
        "matmul", key(device()), *this, b);
}
