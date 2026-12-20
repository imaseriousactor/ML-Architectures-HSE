#pragma once
#include "../tensor/tensor.hpp"
#include <functional>
using Binary = std::function<Tensor(const Tensor &, const Tensor &)>;
using Reduce = std::function<Tensor(const Tensor &)>;
void register_cpu();
void register_gpu();
gpu_math::GPUManager &gpu_manager();
