#include "common/devices.hpp"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace opencl_common {

cl::Device select_gpu_device(const std::string &vendor, size_t index, bool cpu) {
  auto lower = [](std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
  };
  const auto wanted = lower(vendor);
  std::vector<cl::Platform> platforms;
  cl::Platform::get(&platforms);
  for (const auto &platform : platforms) {
    std::vector<cl::Device> devices;
    try {
      platform.getDevices(cpu ? CL_DEVICE_TYPE_CPU : CL_DEVICE_TYPE_GPU, &devices);
    } catch (const cl::Error &err) {
      if (err.err() == CL_DEVICE_NOT_FOUND) continue;
      throw;
    }
    for (const auto &device : devices) {
      const auto label = lower(device.getInfo<CL_DEVICE_VENDOR>() + " " + device.getInfo<CL_DEVICE_NAME>());
      if (label.find(wanted) != std::string::npos && index-- == 0) return device;
    }
  }
  throw std::runtime_error(cpu ? "OpenCL CPU device not found!" : "OpenCL GPU device not found!");
}

bool supports_fp64(const cl::Device &device) {
  return device.getInfo<CL_DEVICE_DOUBLE_FP_CONFIG>() != 0;
}

cl::Program build_program(const cl::Context &context, const cl::Device &device,
                          const std::string &source,
                          const std::string &options) {
  cl::Program program(context, source);
  try {
    auto opts = options;
    if (opts.empty()) opts = "-cl-std=CL1.2";
    program.build({device}, opts.c_str());
  } catch (const cl::BuildError &err) {
    const std::string log =
        program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device);
    std::cerr << "Ошибка компиляции ядер:\n" << log << std::endl;
    throw;
  }
  return program;
}

} // namespace opencl_common