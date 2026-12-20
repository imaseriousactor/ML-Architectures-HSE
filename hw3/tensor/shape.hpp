#pragma once

#include "types.hpp"

#include <initializer_list>
#include <stdexcept>
#include <limits>
#include <iostream>
#include <vector>

class Shape {
public:
    Shape() = default;

    Shape(std::initializer_list<index_t> dims) : dims_(dims) {}

    Shape(const std::vector<index_t> &dims) : dims_(dims) {}

    index_t rang() const { return static_cast<index_t>(dims_.size()); }

    index_t numel() const {
        index_t n = 1;
        for (auto d : dims_) {
            if (d < 0 || (d && n > std::numeric_limits<index_t>::max() / d))
                throw std::runtime_error("invalid shape");
            n *= d;
        }
        return n;
    }

    index_t dim(index_t idx) const { return dims_.at(idx < 0 ? rang() + idx : idx); }

    bool operator==(const Shape &other) const { return dims_ == other.dims_; }
    bool operator!=(const Shape &other) const { return !(*this == other); }

    const std::vector<index_t> &dims() const { return dims_; }

    friend std::ostream &operator<<(std::ostream &os, const Shape &s) {
        os << "[";
        for (size_t i = 0; i < s.dims_.size(); ++i) {
            os << (i ? ", " : "") << s.dims_[i];
        }
        os << "]";
        return os;
    }

private:
    std::vector<index_t> dims_;
};
