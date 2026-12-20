#pragma once

#include "shape.hpp"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <vector>

inline coords_t make_continuous_strides(const Shape &shape) {
    coords_t strides(static_cast<size_t>(shape.rang()));
    shape.numel();
    index_t stride = 1;
    for (index_t i = shape.rang(); i > 0; --i) {
        strides[i - 1] = stride;
        auto d = shape.dim(i - 1);
        if (d && stride > std::numeric_limits<index_t>::max() / d)
            throw std::runtime_error("stride overflow");
        stride *= d;
    }
    return strides;
}

class TensorLayout {
public:
    TensorLayout() = default;

    TensorLayout(const Shape &shape, const coords_t &strides, index_t offset)
        : shape_(shape), strides_(strides), offset_(offset) {
        is_contiguous_ = strides_ == make_continuous_strides(shape_);
    }

    explicit TensorLayout(const Shape &shape)
        : shape_(shape), strides_(make_continuous_strides(shape)), offset_(0) {
        is_contiguous_ = true;
    }

    index_t idxravel(const coords_t &coords) const {
        if (coords.size() != strides_.size())
            throw std::runtime_error("rank mismatch");
        index_t idx = offset_;
        for (size_t i = 0; i < coords.size(); ++i) {
            if (coords[i] < 0 || coords[i] >= shape_.dim(i))
                throw std::out_of_range("coords");
            idx += coords[i] * strides_[i];
        }
        return idx;
    }

    const Shape &shape() const { return shape_; }
    const coords_t &strides() const { return strides_; }
    index_t offset() const { return offset_; }
    bool is_contiguous() const { return is_contiguous_; }

private:
    Shape shape_;
    coords_t strides_;
    index_t offset_{0};
    bool is_contiguous_{true};
};
