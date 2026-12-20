#pragma once

#include "dispatch_key.hpp"
#include "../tensor/types.hpp"

#include <any>
#include <array>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

struct FunctionTable final {
    explicit FunctionTable(const std::string &name) : name_(name) {}

    template <typename Func>
    void add_func(const dispatch_key_t &key, const Func &func) {
        table_.at(key.index()) = func;
    }

    template <typename Result, typename... Args>
    Result call(const dispatch_key_t &key, Args... args) const {
        return std::any_cast<const std::function<Result(Args...)> &>(table_.at(key.index()))(
            std::forward<Args>(args)...);
    }

    std::string name_;
    std::array<std::any, num_runtime_items> table_;
};
