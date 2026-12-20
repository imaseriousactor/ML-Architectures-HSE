#include "variable.hpp"
#include <unordered_set>

Variable::Variable(const Tensor &data) : pimpl_(std::make_shared<VariableImpl>()) {
    if (data.dtype() == dtype_t::Int32)
        throw std::runtime_error("gradients require floating point dtype");
    pimpl_->data = data;
    zero_grad();
}

void Variable::zero_grad() {
    pimpl_->grad = Tensor::full(data().shape(), data().dtype(), data().device(), 0);
}

void Variable::backward() {
    if (data().shape().numel() != 1)
        throw std::runtime_error("backward requires scalar result");
    std::vector<std::shared_ptr<VariableImpl>> order;
    std::unordered_set<VariableImpl *> visited;
    std::function<void(const std::shared_ptr<VariableImpl> &)> visit = [&](const auto &node) {
        if (!visited.insert(node.get()).second)
            return;
        for (const auto &child : node->children)
            visit(child);
        order.push_back(node);
    };
    visit(pimpl_);
    for (auto &node : order)
        node->grad = Tensor::full(node->data.shape(), node->data.dtype(), node->data.device(), 0);
    pimpl_->grad = Tensor::full(data().shape(), data().dtype(), data().device(), 1);
    for (auto it = order.rbegin(); it != order.rend(); ++it)
        (*it)->backward_fn((*it)->grad);
}

Variable Variable::to(device_t device) const {
    if (data().device() == device)
        return *this;
    Variable res(data().to(device), {*this});
    res.pimpl_->backward_fn = [a = *this](const Tensor &out_grad) {
        a.pimpl_->grad += out_grad.to(a.data().device());
    };
    return res;
}
