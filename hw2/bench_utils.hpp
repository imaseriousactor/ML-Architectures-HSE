#pragma once
#include <benchmark/benchmark.h>
#include <vector>

namespace bench {
constexpr size_t seed = 42;
inline void problems(benchmark::Benchmark *b, const std::vector<long> &blocks) {
  const std::vector<long> problem_size = {1024, 4096, 1024 * 1024, 1024 * 1024 * 3};
  for (auto size : problem_size)
    for (auto block : blocks) b->Args({size, block});
}
inline void matmul_problems(benchmark::Benchmark *b, const std::vector<long> &tiles) {
  const std::vector<long> matrix_size = {64, 128, 256, 512};
  for (auto size : matrix_size)
    for (auto tile : tiles) b->Args({size, tile});
}
} // namespace bench
