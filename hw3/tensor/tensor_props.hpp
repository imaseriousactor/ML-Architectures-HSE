#pragma once

#include "tensor_layout.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

class TensorProperties {
public:
    TensorProperties() = default;

    TensorProperties(const Shape &shape, dtype_t dtype = dtype_t::Float32,
                     device_t device = device_t::CPU)
        : layout_(shape), dtype_(dtype), device_(device) {}

    TensorProperties &with_shape(const Shape &shape) {
        if (shape.rang() == layout_.shape().rang())
            layout_ = TensorLayout(shape, layout_.strides(), layout_.offset());
        else
            layout_ = TensorLayout(shape);
        return *this;
    }

    TensorProperties &with_strides(const coords_t &strides) {
        layout_ = TensorLayout(layout_.shape(), strides, layout_.offset());
        return *this;
    }

    TensorProperties &with_offset(index_t offset) {
        layout_ = TensorLayout(layout_.shape(), layout_.strides(), offset);
        return *this;
    }

    TensorProperties &with_device(device_t device) {
        device_ = device;
        return *this;
    }

    TensorProperties &with_dtype(dtype_t dtype) {
        dtype_ = dtype;
        return *this;
    }

    const Shape &shape() const { return layout_.shape(); }
    const coords_t &strides() const { return layout_.strides(); }
    index_t offset() const { return layout_.offset(); }
    bool is_contiguous() const { return layout_.is_contiguous(); }
    dtype_t dtype() const { return dtype_; }
    device_t device() const { return device_; }
    const TensorLayout &layout() const { return layout_; }

    TensorProperties squeeze(index_t dim) const {
        if (dim < 0)
            dim += layout_.shape().rang();
        if (layout_.shape().dim(dim) != 1) {
            throw std::runtime_error("squeeze: dim != 1");
        }
        auto new_dims = layout_.shape().dims();
        auto new_strides = layout_.strides();
        new_dims.erase(new_dims.begin() + dim);
        new_strides.erase(new_strides.begin() + dim);
        TensorProperties res = *this;
        res.layout_ = TensorLayout(Shape(new_dims), new_strides, layout_.offset());
        return res;
    }

    TensorProperties unsqueeze(index_t dim) const {
        if (dim < 0)
            dim += layout_.shape().rang() + 1;
        auto new_dims = layout_.shape().dims();
        auto new_strides = layout_.strides();
        index_t new_stride = 1;
        if (!new_strides.empty()) {
            new_stride = (dim < static_cast<index_t>(new_strides.size()))
                             ? new_strides[dim]
                             : new_strides.back() * new_dims.back();
        }
        new_dims.insert(new_dims.begin() + dim, 1);
        new_strides.insert(new_strides.begin() + dim, new_stride);
        TensorProperties res = *this;
        res.layout_ = TensorLayout(Shape(new_dims), new_strides, layout_.offset());
        return res;
    }

    TensorProperties transpose() const {
        if (layout_.shape().rang() != 2) {
            throw std::runtime_error("transpose: only 2D supported here");
        }
        TensorProperties res = *this;
        res.layout_ = TensorLayout(Shape{shape().dim(1), shape().dim(0)},
                                   {strides()[1], strides()[0]}, offset());
        return res;
    }

    void check_compatible(const TensorProperties &other) const {
        if (dtype_ != other.dtype_) {
            throw std::runtime_error("dtype mismatch: " + to_string(dtype_) + " vs " +
                                     to_string(other.dtype_));
        }
        if (shape() != other.shape())
            throw std::runtime_error("shape mismatch");
        if (device() != other.device())
            throw std::runtime_error("device mismatch");
    }

private:
    TensorLayout layout_;
    dtype_t dtype_{dtype_t::Float32};
    device_t device_{device_t::CPU};
};
