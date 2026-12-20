#pragma once
#include "../tensor/tensor.hpp"
#include <functional>
#include <memory>
#include <vector>

struct VariableImpl {
    Tensor data;
    Tensor grad;
    std::vector<std::shared_ptr<VariableImpl>> children;
    std::function<void(const Tensor &)> backward_fn{[](const auto &) {}};
};

struct Variable {
    explicit Variable(const Tensor &data);
    Variable(const Tensor &data, const std::vector<Variable> &children) : Variable(data) {
        for (auto &child : children) {
            pimpl_->children.push_back(child.pimpl_);
        }
    }
    void backward();
    void zero_grad();
    Variable to(device_t device) const;
    const Tensor &data() const { return pimpl_->data; }
    const Tensor &grad() const { return pimpl_->grad; }
    Variable sum() const;
    std::shared_ptr<VariableImpl> pimpl_;
};
