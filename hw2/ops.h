#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gpu_math {

enum class BinOp { Add, Sub, Mul, Div };
enum class Act { Silu, Gelu };

template <typename T> struct SumType { using type = T; };
template <> struct SumType<int32_t> { using type = int64_t; };
template <typename T> using sum_t = typename SumType<T>::type;
template <typename T> struct ActivationType { using type = T; };
template <> struct ActivationType<int32_t> { using type = float; };
template <typename T> using activation_t = typename ActivationType<T>::type;

namespace detail {
struct GPUState;
struct BufferState;
struct Access;
}

template <typename T> class GPUBuffer {
 public:
  size_t size() const;
  void load(const std::vector<T> &data);
  std::vector<T> store() const;

 private:
  explicit GPUBuffer(std::shared_ptr<detail::BufferState> impl);
  std::shared_ptr<detail::BufferState> impl_;
  friend class GPUManager;
  friend struct detail::Access;
};

class GPUManager {
 public:
  explicit GPUManager(const std::string &vendor = "", size_t index = 0);
  ~GPUManager();
  GPUManager(const GPUManager &) = delete;
  GPUManager &operator=(const GPUManager &) = delete;

  template <typename T> GPUBuffer<T> empty_1d(size_t n) const;
  template <typename T> GPUBuffer<T> load_1d(const std::vector<T> &data) const;
  void sync() const;
  std::string device_name() const;
  std::string device_info() const;
  bool is_gpu() const;
  bool supports_fp64() const;
  bool supports_block(size_t local) const;
  bool supports_tile(size_t tile, size_t element_bytes) const;

  void begin_profile();
  double end_profile_ms();

 private:
  std::shared_ptr<detail::GPUState> state_;
};

template <typename T>
void binary(const GPUBuffer<T> &a, const GPUBuffer<T> &b, GPUBuffer<T> &out,
            BinOp op, size_t local = 256);
template <typename T>
GPUBuffer<T> binary(const GPUBuffer<T> &a, const GPUBuffer<T> &b,
                    BinOp op, size_t local = 256);

template <typename T> sum_t<T> sum(const GPUBuffer<T> &a, size_t local = 256);
template <typename T> double mean(const GPUBuffer<T> &a, size_t local = 256);

template <typename T>
void activation(const GPUBuffer<T> &in, GPUBuffer<activation_t<T>> &out,
                Act act, size_t local = 256);
template <typename T>
GPUBuffer<activation_t<T>> activation(const GPUBuffer<T> &in, Act act,
                                     size_t local = 256);

template <typename T>
void matmul(const GPUBuffer<T> &a, const GPUBuffer<T> &b, GPUBuffer<T> &c,
            size_t m, size_t n, size_t k, size_t tile = 16, bool tiled = true);
template <typename T>
GPUBuffer<T> matmul(const GPUBuffer<T> &a, const GPUBuffer<T> &b,
                    size_t m, size_t n, size_t k, size_t tile = 16, bool tiled = true);

} // namespace gpu_math
