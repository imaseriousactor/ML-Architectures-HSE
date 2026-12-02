#include "ops.h"
#include "common/devices.hpp"
#include "kernel_source.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace gpu_math {
namespace detail {

template <typename T> const char *type_name();
template <> const char *type_name<int32_t>() { return "int"; }
template <> const char *type_name<float>() { return "float"; }
template <> const char *type_name<double>() { return "double"; }

size_t product(size_t a, size_t b) {
  if (b && a > std::numeric_limits<size_t>::max() / b)
    throw std::overflow_error("Buffer size overflow");
  return a * b;
}
size_t ceil_div(size_t a, size_t b) { return a / b + (a % b != 0); }
size_t round_up(size_t n, size_t local) { return product(ceil_div(n, local), local); }

class KernelCache {
 public:
  template <typename T>
  cl::Kernel &get(const cl::Context &context, const cl::Device &device,
                  const std::string &name, size_t tile = 16) {
    const std::string key = std::string(type_name<T>()) + "/" + std::to_string(tile);
    auto p = programs_.find(key);
    if (p == programs_.end()) {
      const std::string type = type_name<T>();
      const std::string acc = std::is_integral_v<T> ? "long" : type;
      const std::string real = std::is_same_v<T, double> ? "double" : "float";
      const std::string options = "-cl-std=CL1.2 -DTYPE=" + type + " -DACC=" + acc +
          " -DREAL=" + real + " -DUSE_DOUBLE=" + (std::is_same_v<T, double> ? "1" : "0") +
          " -DTS=" + std::to_string(tile);
      p = programs_.emplace(key, opencl_common::build_program(context, device, kernel_source, options)).first;
    }
    const std::string kernel_key = key + "/" + name;
    auto k = kernels_.find(kernel_key);
    if (k == kernels_.end())
      k = kernels_.emplace(kernel_key, cl::Kernel(p->second, name.c_str())).first;
    return k->second;
  }
 private:
  std::map<std::string, cl::Program> programs_;
  std::map<std::string, cl::Kernel> kernels_;
};

struct GPUState {
  cl::Device device;
  cl::Context context;
  cl::CommandQueue queue;
  KernelCache kernels;
  bool profiling = false;
  std::vector<cl::Event> events;

  explicit GPUState(cl::Device d) : device(std::move(d)), context(device),
      queue(context, device, CL_QUEUE_PROFILING_ENABLE) {}

  bool supports_block(size_t local) const {
    const auto items = device.getInfo<CL_DEVICE_MAX_WORK_ITEM_SIZES>();
    return local && local <= device.getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>() &&
        local <= items[0];
  }
  bool supports_tile(size_t tile, size_t bytes) const {
    const auto items = device.getInfo<CL_DEVICE_MAX_WORK_ITEM_SIZES>();
    return tile && bytes && tile <= device.getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>() / tile &&
        items.size() >= 2 && tile <= items[0] && tile <= items[1] &&
        tile <= device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>() / tile / 2 / bytes;
  }
  void launch(cl::Kernel &kernel, const cl::NDRange &global, const cl::NDRange &local,
              size_t local_count) {
    if (local_count > kernel.getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(device) ||
        kernel.getWorkGroupInfo<CL_KERNEL_LOCAL_MEM_SIZE>(device) > device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>())
      throw std::invalid_argument("Work-group exceeds kernel resource limits");
    cl::Event event;
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, global, local, nullptr,
                                profiling ? &event : nullptr);
    if (profiling) events.push_back(event);
  }
};

struct BufferState {
  std::shared_ptr<GPUState> owner;
  cl::Buffer buffer;
  size_t n;
  BufferState(std::shared_ptr<GPUState> state, size_t count, size_t bytes)
      : owner(std::move(state)), buffer(owner->context, CL_MEM_READ_WRITE,
          product(std::max(size_t(1), count), bytes)), n(count) {}
};

struct Access {
  template <typename T> static BufferState &get(const GPUBuffer<T> &a) { return *a.impl_; }
  template <typename T>
  static GPUBuffer<T> make(const std::shared_ptr<GPUState> &state, size_t n) {
    if constexpr (std::is_same_v<T, double>) {
      if (!opencl_common::supports_fp64(state->device))
        throw std::runtime_error("This OpenCL device does not support float64");
    }
    return GPUBuffer<T>(std::make_shared<BufferState>(state, n, sizeof(T)));
  }
};

void same_owner(const BufferState &a, const BufferState &b) {
  if (a.owner != b.owner) throw std::invalid_argument("Buffers belong to different GPU managers");
}
void check_block(const GPUState &state, size_t local) {
  if (!state.supports_block(local)) throw std::invalid_argument("Unsupported work-group size");
}
} // namespace detail

using detail::Access;

GPUManager::GPUManager(const std::string &vendor, size_t index) {
  const char *kind = std::getenv("HW2_DEVICE");
  if (kind && std::string(kind) != "gpu" && std::string(kind) != "cpu")
    throw std::invalid_argument("HW2_DEVICE must be gpu or cpu");
  state_ = std::make_shared<detail::GPUState>(opencl_common::select_gpu_device(
      vendor, index, kind && std::string(kind) == "cpu"));
}
GPUManager::~GPUManager() = default;
void GPUManager::sync() const { state_->queue.finish(); }
bool GPUManager::is_gpu() const { return state_->device.getInfo<CL_DEVICE_TYPE>() & CL_DEVICE_TYPE_GPU; }
bool GPUManager::supports_fp64() const { return opencl_common::supports_fp64(state_->device); }
bool GPUManager::supports_block(size_t local) const { return state_->supports_block(local); }
bool GPUManager::supports_tile(size_t tile, size_t bytes) const { return state_->supports_tile(tile, bytes); }
std::string GPUManager::device_name() const { return state_->device.getInfo<CL_DEVICE_NAME>(); }
std::string GPUManager::device_info() const {
  return std::string(is_gpu() ? "GPU: " : "CPU OpenCL: ") + device_name() +
      "\nvendor: " + state_->device.getInfo<CL_DEVICE_VENDOR>() +
      "\ndriver: " + state_->device.getInfo<CL_DRIVER_VERSION>() +
      "\nOpenCL: " + state_->device.getInfo<CL_DEVICE_VERSION>() +
      "\ncompute units: " + std::to_string(state_->device.getInfo<CL_DEVICE_MAX_COMPUTE_UNITS>()) +
      "\nmax work-group: " + std::to_string(state_->device.getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>()) +
      "\nlocal memory: " + std::to_string(state_->device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>()) +
      "\nfp64: " + (supports_fp64() ? "yes" : "no");
}
void GPUManager::begin_profile() {
  if (state_->profiling) throw std::logic_error("Profiling already started");
  sync();
  state_->events.clear();
  state_->profiling = true;
}
double GPUManager::end_profile_ms() {
  if (!state_->profiling) throw std::logic_error("Profiling not started");
  sync();
  state_->profiling = false;
  double ns = 0;
  for (auto &event : state_->events) {
    const cl_ulong start = event.getProfilingInfo<CL_PROFILING_COMMAND_START>();
    const cl_ulong end = event.getProfilingInfo<CL_PROFILING_COMMAND_END>();
    ns += double(end - start);
  }
  state_->events.clear();
  return ns / 1e6; 
}

template <typename T>
GPUBuffer<T>::GPUBuffer(std::shared_ptr<detail::BufferState> impl) : impl_(std::move(impl)) {}
template <typename T> size_t GPUBuffer<T>::size() const { return impl_->n; }
template <typename T> void GPUBuffer<T>::load(const std::vector<T> &data) {
  if (data.size() != size()) throw std::invalid_argument("Buffer load size mismatch");
  if (size()) impl_->owner->queue.enqueueWriteBuffer(impl_->buffer, CL_TRUE, 0,
      size() * sizeof(T), data.data());
}
template <typename T> std::vector<T> GPUBuffer<T>::store() const {
  std::vector<T> data(size());
  if (size()) impl_->owner->queue.enqueueReadBuffer(impl_->buffer, CL_TRUE, 0,
      size() * sizeof(T), data.data());
  return data;
}
template <typename T> GPUBuffer<T> GPUManager::empty_1d(size_t n) const {
  return Access::make<T>(state_, n);
}
template <typename T> GPUBuffer<T> GPUManager::load_1d(const std::vector<T> &data) const {
  auto a = empty_1d<T>(data.size());
  a.load(data);
  return a;
}

template <typename T>
void binary(const GPUBuffer<T> &a, const GPUBuffer<T> &b, GPUBuffer<T> &out,
            BinOp op, size_t local) {
  auto &x = Access::get(a), &y = Access::get(b), &z = Access::get(out);
  detail::same_owner(x, y);
  detail::same_owner(x, z);
  if (a.size() != b.size() || a.size() != out.size())
    throw std::invalid_argument("Binary size mismatch");
  if (op < BinOp::Add || op > BinOp::Div) throw std::invalid_argument("Unknown binary operation");
  detail::GPUState &s = *x.owner;
  detail::check_block(s, local);
  if (!a.size()) return;
  auto &kernel = s.kernels.get<T>(s.context, s.device, "binary_kernel");
  kernel.setArg(0, x.buffer);
  kernel.setArg(1, y.buffer);
  kernel.setArg(2, z.buffer);
  kernel.setArg(3, cl_ulong(a.size()));
  kernel.setArg(4, int(op));
  s.launch(kernel, cl::NDRange(detail::round_up(a.size(), local)), cl::NDRange(local), local);
}
template <typename T>
GPUBuffer<T> binary(const GPUBuffer<T> &a, const GPUBuffer<T> &b, BinOp op, size_t local) {
  auto out = Access::make<T>(Access::get(a).owner, a.size());
  binary(a, b, out, op, local);
  return out;
}

template <typename T> sum_t<T> sum(const GPUBuffer<T> &a, size_t local) {
  auto &x = Access::get(a);
  detail::GPUState &s = *x.owner;
  detail::check_block(s, local);
  if (local < 2 || (local & (local - 1)))
    throw std::invalid_argument("Reduction block must be a power of two >= 2");
  if (detail::product(local, sizeof(sum_t<T>)) > s.device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>())
    throw std::invalid_argument("Reduction local memory exceeds device limit");
  if (!a.size()) return sum_t<T>(0);

  const size_t capacity = detail::ceil_div(a.size(), local);
  cl::Buffer buf0(s.context, CL_MEM_READ_WRITE, detail::product(capacity, sizeof(sum_t<T>)));
  cl::Buffer buf1(s.context, CL_MEM_READ_WRITE, detail::product(capacity, sizeof(sum_t<T>)));
  auto run_pass = [&](const cl::Buffer &src, cl::Buffer &dst, size_t len, bool first) {
    size_t nblocks = detail::ceil_div(len, local);
    auto &kernel = s.kernels.get<T>(s.context, s.device, first ? "reduce_first" : "reduce_pass");
    kernel.setArg(0, src);
    kernel.setArg(1, dst);
    kernel.setArg(2, cl_ulong(len));
    kernel.setArg(3, cl::Local(local * sizeof(sum_t<T>)));
    s.launch(kernel, cl::NDRange(detail::product(nblocks, local)), cl::NDRange(local), local);
    return nblocks;
  };

  size_t len = run_pass(x.buffer, buf0, a.size(), true);
  cl::Buffer *src = &buf0, *dst = &buf1;
  while (len > 1) {
    len = run_pass(*src, *dst, len, false);
    std::swap(src, dst);
  }
  sum_t<T> result = 0;
  s.queue.enqueueReadBuffer(*src, CL_TRUE, 0, sizeof(result), &result);
  return result;
}
template <typename T> double mean(const GPUBuffer<T> &a, size_t local) {
  if (!a.size()) throw std::invalid_argument("Mean of an empty array");
  return double(sum(a, local)) / a.size();
}

template <typename T>
void activation(const GPUBuffer<T> &in, GPUBuffer<activation_t<T>> &out,
                Act act, size_t local) {
  auto &x = Access::get(in);
  auto &z = Access::get(out);
  detail::same_owner(x, z);
  if (in.size() != out.size()) throw std::invalid_argument("Activation size mismatch");
  if (act != Act::Silu && act != Act::Gelu) throw std::invalid_argument("Unknown activation");
  detail::GPUState &s = *x.owner;
  detail::check_block(s, local);
  if (!in.size()) return;
  auto &kernel = s.kernels.get<T>(s.context, s.device, "activation_kernel");
  kernel.setArg(0, x.buffer);
  kernel.setArg(1, z.buffer);
  kernel.setArg(2, cl_ulong(in.size()));
  kernel.setArg(3, int(act));
  s.launch(kernel, cl::NDRange(detail::round_up(in.size(), local)), cl::NDRange(local), local);
}
template <typename T>
GPUBuffer<activation_t<T>> activation(const GPUBuffer<T> &in, Act act, size_t local) {
  auto out = Access::make<activation_t<T>>(Access::get(in).owner, in.size());
  activation(in, out, act, local);
  return out;
}

template <typename T>
void matmul(const GPUBuffer<T> &a, const GPUBuffer<T> &b, GPUBuffer<T> &c,
            size_t m, size_t n, size_t k, size_t tile, bool tiled) {
  auto &x = Access::get(a), &y = Access::get(b), &z = Access::get(c);
  detail::same_owner(x, y);
  detail::same_owner(x, z);
  if (a.size() != detail::product(m, k) || b.size() != detail::product(k, n) ||
      c.size() != detail::product(m, n)) throw std::invalid_argument("Matmul size mismatch");
  if (x.buffer() == z.buffer() || y.buffer() == z.buffer())
    throw std::invalid_argument("Matmul output must not alias its inputs");
  detail::GPUState &s = *x.owner;
  if (!s.supports_tile(tile, sizeof(T))) throw std::invalid_argument("Unsupported matrix tile");
  if (!m || !n) return;
  auto &kernel = s.kernels.get<T>(s.context, s.device, tiled ? "tiled_gemm" : "naive_gemm", tile);
  kernel.setArg(0, cl_ulong(m));
  kernel.setArg(1, cl_ulong(n));
  kernel.setArg(2, cl_ulong(k));
  kernel.setArg(3, x.buffer);
  kernel.setArg(4, y.buffer);
  kernel.setArg(5, z.buffer);
  s.launch(kernel, cl::NDRange(detail::round_up(m, tile), detail::round_up(n, tile)),
            cl::NDRange(tile, tile), tile * tile);
}
template <typename T>
GPUBuffer<T> matmul(const GPUBuffer<T> &a, const GPUBuffer<T> &b,
                    size_t m, size_t n, size_t k, size_t tile, bool tiled) {
  auto c = Access::make<T>(Access::get(a).owner, detail::product(m, n));
  matmul(a, b, c, m, n, k, tile, tiled);
  return c;
}

#define INSTANTIATE(T) \
  template class GPUBuffer<T>; \
  template GPUBuffer<T> GPUManager::empty_1d<T>(size_t) const; \
  template GPUBuffer<T> GPUManager::load_1d<T>(const std::vector<T> &) const; \
  template void binary<T>(const GPUBuffer<T> &, const GPUBuffer<T> &, GPUBuffer<T> &, BinOp, size_t); \
  template GPUBuffer<T> binary<T>(const GPUBuffer<T> &, const GPUBuffer<T> &, BinOp, size_t); \
  template sum_t<T> sum<T>(const GPUBuffer<T> &, size_t); \
  template double mean<T>(const GPUBuffer<T> &, size_t); \
  template void activation<T>(const GPUBuffer<T> &, GPUBuffer<activation_t<T>> &, Act, size_t); \
  template GPUBuffer<activation_t<T>> activation<T>(const GPUBuffer<T> &, Act, size_t); \
  template void matmul<T>(const GPUBuffer<T> &, const GPUBuffer<T> &, GPUBuffer<T> &, size_t, size_t, size_t, size_t, bool); \
  template GPUBuffer<T> matmul<T>(const GPUBuffer<T> &, const GPUBuffer<T> &, size_t, size_t, size_t, size_t, bool);
INSTANTIATE(int32_t)
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace gpu_math
