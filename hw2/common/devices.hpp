#pragma once
#include <CL/opencl.hpp>
#include <string>

namespace opencl_common {
cl::Device select_gpu_device(const std::string &vendor = "", size_t index = 0,
                             bool cpu = false);
bool supports_fp64(const cl::Device &device);
cl::Program build_program(const cl::Context &context, const cl::Device &device,
                          const std::string &source, const std::string &options);
} // namespace opencl_common
