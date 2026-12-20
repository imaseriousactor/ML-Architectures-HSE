#pragma once

#include "dispatch_key.hpp"
#include "function_table.hpp"

#include <map>
#include <stdexcept>
#include <string>
#include <utility>

class Dispatcher final {
public:
    static Dispatcher &instance() {
        static Dispatcher dispatcher;
        return dispatcher;
    }

    template <typename Func>
    void add_func(const std::string &name, const dispatch_key_t &key, const Func &func) {
        table_for(name).add_func(key, func);
    }

    const FunctionTable &find(const std::string &name) const { return tables_.at(name); }

    template <typename Result, typename... Args>
    Result call(const std::string &name, const dispatch_key_t &key, Args... args) const {
        return find(name).call<Result, Args...>(key, std::forward<Args>(args)...);
    }

private:
    Dispatcher() = default;
    Dispatcher(const Dispatcher &) = delete;
    Dispatcher &operator=(const Dispatcher &) = delete;

    FunctionTable &table_for(const std::string &name) {
        return tables_.try_emplace(name, name).first->second;
    }

    std::map<std::string, FunctionTable> tables_;
};
