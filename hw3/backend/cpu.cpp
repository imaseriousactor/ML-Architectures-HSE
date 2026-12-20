#include "backend.hpp"
#include "cpu_ops.hpp"
#include "../dispatch/dispatcher.hpp"
#include <algorithm>
#include <limits>

template <typename T>
static const std::vector<T> &data(const Tensor &a) {
    return std::get<std::vector<T>>(a.impl().storage());
}

static Tensor binary(const Tensor &a, const Tensor &b, simd_math::BinOp op) {
    return DISPATCH_TYPE(a.dtype(), [&]() {
        const auto &x = data<scalar_t>(a), &y = data<scalar_t>(b);
        std::vector<scalar_t> out(x.size());
        if (!out.empty())
            simd_math::binary_parallel(x.data(), y.data(), out.data(), out.size(), op);
        return Tensor::from_vector(out, a.shape());
    });
}

static Tensor sum(const Tensor &a) {
    return DISPATCH_TYPE(a.dtype(), [&]() {
        const auto &x = data<scalar_t>(a);
        auto s = x.empty()
            ? simd_math::sum_t<scalar_t>{}
            : simd_math::sum_parallel(x.data(), x.size());
        if constexpr (std::is_same_v<scalar_t, int32_t>)
            if (s < std::numeric_limits<int32_t>::min() || s > std::numeric_limits<int32_t>::max())
                throw std::overflow_error("int32 sum overflow");
        return Tensor::from_values<scalar_t>({static_cast<scalar_t>(s)}, Shape{});
    });
}

static Tensor matmul(const Tensor &a, const Tensor &b) {
    return DISPATCH_TYPE(a.dtype(), [&]() {
        auto m = a.shape().dim(0), k = a.shape().dim(1), n = b.shape().dim(1);
        const auto &x = data<scalar_t>(a), &y = data<scalar_t>(b);
        std::vector<scalar_t> out(Shape{m, n}.numel());
        if (m && n && k) {
            if (m == n && n == k)
                simd_math::matmul_parallel(x.data(), y.data(), out.data(), n);
            else {
                auto side = std::max({m, n, k});
                std::vector<scalar_t> aa(Shape{side, side}.numel()), bb(aa.size()), cc(aa.size());
                for (index_t i = 0; i < m; ++i)
                    std::copy_n(x.data() + i * k, k, aa.data() + i * side);
                for (index_t i = 0; i < k; ++i)
                    std::copy_n(y.data() + i * n, n, bb.data() + i * side);
                simd_math::matmul_parallel(aa.data(), bb.data(), cc.data(), side);
                for (index_t i = 0; i < m; ++i)
                    std::copy_n(cc.data() + i * side, n, out.data() + i * n);
            }
        }
        return Tensor::from_vector(out, Shape{m, n});
    });
}

void register_cpu() {
    auto &d = Dispatcher::instance();
    dispatch_key_t key(device_t::CPU, backend_t::SIMD);
    using O = simd_math::BinOp;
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
