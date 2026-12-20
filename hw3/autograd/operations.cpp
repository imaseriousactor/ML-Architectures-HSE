#include "operations.hpp"

Variable operator+(const Variable &a, const Variable &b) {
    Variable res(a.data() + b.data(), {a, b});
    res.pimpl_->backward_fn = [a, b](const auto &out_grad) {
        a.pimpl_->grad += out_grad;
        b.pimpl_->grad += out_grad;
    };
    return res;
}

Variable operator-(const Variable &a, const Variable &b) {
    Variable res(a.data() - b.data(), {a, b});
    res.pimpl_->backward_fn = [a, b](const auto &out_grad) {
        a.pimpl_->grad += out_grad;
        b.pimpl_->grad = b.pimpl_->grad - out_grad;
    };
    return res;
}

Variable operator*(const Variable &a, const Variable &b) {
    Variable res(a.data() * b.data(), {a, b});
    res.pimpl_->backward_fn = [a, b](const auto &out_grad) {
        a.pimpl_->grad += out_grad * b.data();
        b.pimpl_->grad += out_grad * a.data();
    };
    return res;
}

Variable operator/(const Variable &a, const Variable &b) {
    Variable res(a.data() / b.data(), {a, b});
    res.pimpl_->backward_fn = [a, b](const auto &out_grad) {
        a.pimpl_->grad += out_grad / b.data();
        b.pimpl_->grad = b.pimpl_->grad - out_grad * a.data() / (b.data() * b.data());
    };
    return res;
}

Variable Variable::sum() const {
    Variable res(data().sum(), {*this});
    res.pimpl_->backward_fn = [a = *this](const Tensor &out_grad) {
        double value = DISPATCH_TYPE(out_grad.dtype(), [&]() -> double {
            return out_grad.values<scalar_t>().at(0);
        });
        a.pimpl_->grad +=
            Tensor::full(a.data().shape(), a.data().dtype(), a.data().device(), value);
    };
    return res;
}
