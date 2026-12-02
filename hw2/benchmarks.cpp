#include "bench_utils.hpp"
#include "data_generators.hpp"
#include "ops.h"
#include "scalar.h"

#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

using namespace bench;
using gpu_math::Act;
using gpu_math::BinOp;

enum class Impl { Scalar, Gpu };
const char *impl_name(Impl impl) { return impl == Impl::Scalar ? "scalar" : "opencl"; }
template <typename T> const char *type_name();
template <> const char *type_name<int32_t>() { return "int32"; }
template <> const char *type_name<float>() { return "float32"; }
template <> const char *type_name<double>() { return "float64"; }

gpu_math::GPUManager &gpu() {
  static gpu_math::GPUManager manager;
  return manager;
}

template <class F>
void run_timed(benchmark::State &state, Impl impl, F &&f) {
  f();
  gpu().sync();
  double wall_seconds = 0;
  for (auto _ : state) {
    if (impl == Impl::Gpu) gpu().begin_profile();
    auto start = std::chrono::steady_clock::now();
    f();
    if (impl == Impl::Gpu) gpu().sync();
    auto end = std::chrono::steady_clock::now();
    const double wall = std::chrono::duration<double>(end - start).count();
    const double seconds = impl == Impl::Gpu ? gpu().end_profile_ms() / 1000 : wall;
    state.SetIterationTime(seconds);
    wall_seconds += wall;
  }
  state.counters["wall_us"] = wall_seconds * 1e6 / double(state.iterations());
}

template <typename T>
void run_binary(benchmark::State &state, BinOp op, Impl impl) {
  const size_t n = state.range(0), local = state.range(1);
  auto [a, b] = make_test_data<T>(seed, n);
  for (auto &v : b) {
    if constexpr (std::is_integral_v<T>) v %= 100;
    v += 1;
  }
  if constexpr (std::is_integral_v<T>) for (auto &v : a) v %= 100;
  std::vector<T> out(n);
  auto x = gpu().load_1d(a), y = gpu().load_1d(b), z = gpu().empty_1d<T>(n);
  try {
    run_timed(state, impl, [&] {
      if (impl == Impl::Scalar) {
        switch (op) {
          case BinOp::Add: scalar::binary(a.data(), b.data(), out.data(), n, std::plus<T>{}); break;
          case BinOp::Sub: scalar::binary(a.data(), b.data(), out.data(), n, std::minus<T>{}); break;
          case BinOp::Mul: scalar::binary(a.data(), b.data(), out.data(), n, std::multiplies<T>{}); break;
          case BinOp::Div: scalar::binary(a.data(), b.data(), out.data(), n, std::divides<T>{}); break;
        }
        benchmark::DoNotOptimize(out.data());
      } else gpu_math::binary(x, y, z, op, local);
      benchmark::ClobberMemory();
    });
    if (impl == Impl::Gpu) { auto result = z.store(); benchmark::DoNotOptimize(result.data()); }
  } catch (const std::exception &e) { state.SkipWithError(e.what()); }
  state.SetBytesProcessed(int64_t(state.iterations()) * 3 * n * sizeof(T));
}

template <typename T>
void run_reduce(benchmark::State &state, bool is_mean, Impl impl) {
  const size_t n = state.range(0), local = state.range(1);
  auto [a, unused] = make_test_data<T>(seed, n);
  auto x = gpu().load_1d(a);
  try {
    run_timed(state, impl, [&] {
      double result = 0;
      if (impl == Impl::Scalar) {
        result = double(scalar::sum<gpu_math::sum_t<T>>(a.data(), n));
        if (is_mean) result /= n;
      } else {
        result = is_mean ? gpu_math::mean(x, local) : double(gpu_math::sum(x, local));
      }
      benchmark::DoNotOptimize(result);
    });
  } catch (const std::exception &e) { state.SkipWithError(e.what()); }
  state.SetBytesProcessed(int64_t(state.iterations()) * n * sizeof(T));
}

template <typename T>
void run_activation(benchmark::State &state, Act act, Impl impl) {
  using R = gpu_math::activation_t<T>;
  const size_t n = state.range(0), local = state.range(1);
  auto [x, unused] = make_test_data<T>(seed, n);
  for (auto &v : x) {
    if constexpr (std::is_integral_v<T>) v = v % 21 - 10;
    else v = 20 * v - 10;
  }
  std::vector<R> real(x.begin(), x.end()), out(n);
  auto in = gpu().load_1d(x);
  auto z = gpu().empty_1d<R>(n);
  try {
    run_timed(state, impl, [&] {
      if (impl == Impl::Scalar) {
        if (act == Act::Silu) scalar::unary(real.data(), out.data(), n, scalar::Silu{});
        else scalar::unary(real.data(), out.data(), n, scalar::Gelu{});
        benchmark::DoNotOptimize(out.data());
      } else gpu_math::activation(in, z, act, local);
      benchmark::ClobberMemory();
    });
    if (impl == Impl::Gpu) { auto result = z.store(); benchmark::DoNotOptimize(result.data()); }
  } catch (const std::exception &e) { state.SkipWithError(e.what()); }
  state.SetBytesProcessed(int64_t(state.iterations()) * n * (sizeof(T) + sizeof(R)));
}

template <typename T>
void run_matmul(benchmark::State &state, Impl impl, bool tiled) {
  const size_t n = state.range(0), tile = state.range(1);
  auto [a, b] = make_test_data<T>(seed, n * n);
  if constexpr (std::is_integral_v<T>) {
    for (auto &v : a) v %= 100;
    for (auto &v : b) v %= 100;
  }
  std::vector<T> c(n * n);
  auto x = gpu().load_1d(a), y = gpu().load_1d(b), z = gpu().empty_1d<T>(n * n);
  try {
    run_timed(state, impl, [&] {
      if (impl == Impl::Scalar) {
        scalar::matmul(a.data(), b.data(), c.data(), n);
        benchmark::DoNotOptimize(c.data());
      } else gpu_math::matmul(x, y, z, n, n, n, tile, tiled);
      benchmark::ClobberMemory();
    });
    if (impl == Impl::Gpu) { auto result = z.store(); benchmark::DoNotOptimize(result.data()); }
  } catch (const std::exception &e) { state.SkipWithError(e.what()); }
  state.counters[std::is_integral_v<T> ? "OPS" : "FLOPS"] = benchmark::Counter(
      2.0 * n * n * n, benchmark::Counter::kIsIterationInvariantRate,
      benchmark::Counter::OneK::kIs1000);
}

template <typename T>
void run_add_transfers(benchmark::State &state) {
  const size_t n = state.range(0), local = state.range(1);
  auto [a, b] = make_test_data<T>(seed, n);
  auto x = gpu().empty_1d<T>(n), y = gpu().empty_1d<T>(n), z = gpu().empty_1d<T>(n);
  auto run = [&] {
    x.load(a);
    y.load(b);
    gpu_math::binary(x, y, z, BinOp::Add, local);
    auto out = z.store();
    benchmark::DoNotOptimize(out.data());
  };
  run();
  for (auto _ : state) {
    const auto start = std::chrono::steady_clock::now();
    run();
    state.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  }
  state.SetBytesProcessed(int64_t(state.iterations()) * 3 * n * sizeof(T));
}

template <typename T>
void register_for_type() {
  const std::string t = type_name<T>();
  if constexpr (std::is_same_v<T, double>) {
    if (!gpu().supports_fp64()) { std::cerr << "SKIP float64: unsupported device\n"; return; }
  }
  std::vector<long> blocks, tiles;
  for (long local : {32, 64, 128, 256}) if (gpu().supports_block(local)) blocks.push_back(local);
  for (long tile : {8, 16, 32}) if (gpu().supports_tile(tile, sizeof(T))) tiles.push_back(tile);
  const Impl impls[] = {Impl::Scalar, Impl::Gpu};
  const std::pair<const char *, BinOp> binops[] = {
      {"Add", BinOp::Add}, {"Sub", BinOp::Sub}, {"Mul", BinOp::Mul}, {"Div", BinOp::Div}};
  for (Impl impl : impls) {
    const std::string suffix = "/" + t + "/" + impl_name(impl);
    const auto bs = impl == Impl::Gpu ? blocks : std::vector<long>{0};
    const auto ts = impl == Impl::Gpu ? tiles : std::vector<long>{0};
    auto array_args = [&](benchmark::Benchmark *b) { problems(b, bs); };
    auto matrix_args = [&](benchmark::Benchmark *b) { matmul_problems(b, ts); };
    for (auto [name, op] : binops)
      benchmark::RegisterBenchmark((name + suffix).c_str(), run_binary<T>, op, impl)
          ->Apply(array_args)->UseManualTime()->Unit(benchmark::kMicrosecond);
    benchmark::RegisterBenchmark(("Sum" + suffix).c_str(), run_reduce<T>, false, impl)
        ->Apply(array_args)->UseManualTime()->Unit(benchmark::kMicrosecond);
    benchmark::RegisterBenchmark(("Mean" + suffix).c_str(), run_reduce<T>, true, impl)
        ->Apply(array_args)->UseManualTime()->Unit(benchmark::kMicrosecond);
    benchmark::RegisterBenchmark(("SiLU" + suffix).c_str(), run_activation<T>, Act::Silu, impl)
        ->Apply(array_args)->UseManualTime()->Unit(benchmark::kMicrosecond);
    benchmark::RegisterBenchmark(("GELU" + suffix).c_str(), run_activation<T>, Act::Gelu, impl)
        ->Apply(array_args)->UseManualTime()->Unit(benchmark::kMicrosecond);
    benchmark::RegisterBenchmark(("Matmul" + suffix).c_str(), run_matmul<T>, impl, true)
        ->Apply(matrix_args)->UseManualTime()->Unit(benchmark::kMicrosecond);
  }
  auto matrix_args = [&](benchmark::Benchmark *b) { matmul_problems(b, tiles); };
  benchmark::RegisterBenchmark(("MatmulNaive/" + t + "/opencl").c_str(), run_matmul<T>, Impl::Gpu, false)
      ->Apply(matrix_args)->UseManualTime()->Unit(benchmark::kMicrosecond);
  auto array_args = [&](benchmark::Benchmark *b) { problems(b, blocks); };
  benchmark::RegisterBenchmark(("AddTransfers/" + t + "/opencl").c_str(), run_add_transfers<T>)
      ->Apply(array_args)->UseManualTime()->Unit(benchmark::kMicrosecond);
}

int main(int argc, char **argv) {
  try {
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    std::cerr << gpu().device_info() << '\n';
    benchmark::AddCustomContext("compiler", __VERSION__);
    benchmark::AddCustomContext("opencl_device", gpu().device_name());
    benchmark::AddCustomContext("opencl_kind", gpu().is_gpu() ? "GPU" : "CPU (not GPU)");
    benchmark::AddCustomContext("opencl_details", gpu().device_info());
    register_for_type<int32_t>();
    register_for_type<float>();
    register_for_type<double>();
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
  } catch (const std::exception &err) {
    std::cerr << err.what() << '\n';
    return 1;
  }
}
