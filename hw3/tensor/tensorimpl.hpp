#pragma once
#include "tensor_props.hpp"
#include "gpu_ops.hpp"
#include <memory>
#include <utility>
#include <variant>

using storage_t = std::variant<std::vector<float>, std::vector<double>, std::vector<int32_t>,
                               gpu_math::GPUBuffer<float>, gpu_math::GPUBuffer<double>,
                               gpu_math::GPUBuffer<int32_t>>;

class TensorImpl {
public:
    TensorImpl(const TensorProperties &props, storage_t storage)
        : props_(props), storage_(std::move(storage)) {}
    TensorImpl(const TensorImpl &) = delete;
    TensorImpl &operator=(const TensorImpl &) = delete;
    const TensorProperties &properties() const { return props_; }
    const storage_t &storage() const { return storage_; }

private:
    TensorProperties props_;
    storage_t storage_;
};
