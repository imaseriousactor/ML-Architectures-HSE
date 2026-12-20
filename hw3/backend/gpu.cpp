#include "backend.hpp"
#include "../dispatch/dispatcher.hpp"
#include <limits>

gpu_math::GPUManager &gpu_manager() {
    static gpu_math::GPUManager manager;
    return manager;
}

template <typename T>
static const gpu_math::GPUBuffer<T> &data(const Tensor &a) {
    return std::get<gpu_math::GPUBuffer<T>>(a.impl().storage());
}

static Tensor binary(const Tensor &a, const Tensor &b, gpu_math::BinOp op) {
    return DISPATCH_TYPE(a.dtype(), [&]() {
        auto out = gpu_math::binary(data<scalar_t>(a), data<scalar_t>(b), op);
        return Tensor(std::make_shared<TensorImpl>(a.properties(), out));
    });
}

static Tensor sum(const Tensor &a) {
    return DISPATCH_TYPE(a.dtype(), [&]() {
        auto s = gpu_math::sum(data<scalar_t>(a));
        if constexpr (std::is_same_v<scalar_t, int32_t>)
            if (s < std::numeric_limits<int32_t>::min() || s > std::numeric_limits<int32_t>::max())
                throw std::overflow_error("int32 sum overflow");
        return Tensor::from_vector(std::vector<scalar_t>{static_cast<scalar_t>(s)}, Shape{},
                                   device_t::GPU);
    });
}

static Tensor matmul(const Tensor &a, const Tensor &b) {
    return DISPATCH_TYPE(a.dtype(), [&]() {
        auto m = a.shape().dim(0), k = a.shape().dim(1), n = b.shape().dim(1);
        auto out = gpu_math::matmul(data<scalar_t>(a), data<scalar_t>(b), m, n, k);
        return Tensor(std::make_shared<TensorImpl>(
            TensorProperties(Shape{m, n}, a.dtype(), a.device()), out));
    });
}

void register_gpu() {
    auto &d = Dispatcher::instance();
    dispatch_key_t key(device_t::GPU, backend_t::OPENCL);
    using O = gpu_math::BinOp;
    for (auto [name, op] :
         {std::pair{"add", O::Add}, {"sub", O::Sub}, {"mul", O::Mul}, {"div", O::Div}})
        d.add_func(
            name, key,
            Binary([op](const Tensor &a, const Tensor &b) {
                return binary(a, b, op);
            }));
    d.add_func("sum", key, Reduce(sum));
    d.add_func("matmul", key, Binary(matmul));
}
