#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <limits>
#include <vector>

#include "data_generators.hpp"
#include "ops.h"
#include "scalar.h"

using gpu_math::BinOp;
using gpu_math::Act;

const std::vector<size_t> sizes = {0, 1, 7, 8, 17, 1000, 1023, 4096, 100003};
const std::vector<size_t> blocks = {8, 64, 256};

gpu_math::GPUManager &gpu() {
  static gpu_math::GPUManager manager;
  return manager;
}

template <typename T> class GPUTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if constexpr (std::is_same_v<T, double>) {
      if (!gpu().supports_fp64()) GTEST_SKIP() << "Device has no float64";
    }
  }
};
using Types = ::testing::Types<int32_t, float, double>;

template <typename T>
void check_arrays(const std::vector<T> &expected, const std::vector<T> &actual, double tol) {
  ASSERT_EQ(expected.size(), actual.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    double e = expected[i];
    double a = actual[i];
    ASSERT_NEAR(e, a, tol * std::max(1.0, std::abs(e))) << "i = " << i;
  }
}

TEST(Setup, OpenCLWorks) {
  std::cout << gpu().device_info() << "\n";
  auto a = gpu().load_1d<float>({1, 2, 3});
  check_arrays(std::vector<float>{1, 2, 3}, a.store(), 0);
  a.load({4, 5, 6});
  check_arrays(std::vector<float>{4, 5, 6}, a.store(), 0);
  EXPECT_THROW(a.load({1}), std::invalid_argument);
}

template <typename T> class BinaryTest : public GPUTest<T> {};
TYPED_TEST_SUITE(BinaryTest, Types);

template <typename T, class Op>
void check_binary(BinOp op, Op scalar_op) {
  double tol = std::is_integral_v<T> ? 0 : 1e-6;
  for (size_t n : sizes) {
    auto [a, b] = make_test_data<T>(42, n);
    for (size_t i = 0; i < n; ++i) {
      if constexpr (std::is_integral_v<T>) {
        a[i] = a[i] % 201 - 100;
        b[i] = (b[i] % 100 + 1) * (i % 2 ? -1 : 1);
      } else {
        a[i] = T(20) * a[i] - T(10);
        b[i] = (b[i] + 1) * (i % 2 ? -1 : 1);
      }
    }
    std::vector<T> expected(n);
    scalar::binary(a.data(), b.data(), expected.data(), n, scalar_op);
    auto x = gpu().load_1d(a), y = gpu().load_1d(b);
    for (size_t local : blocks) {
      if (!gpu().supports_block(local)) continue;
      SCOPED_TRACE(::testing::Message() << "n=" << n << " local=" << local);
      auto out = gpu_math::binary(x, y, op, local);
      check_arrays(expected, out.store(), tol);
    }
  }
}
TYPED_TEST(BinaryTest, Add) { check_binary<TypeParam>(BinOp::Add, std::plus<TypeParam>()); }
TYPED_TEST(BinaryTest, Sub) { check_binary<TypeParam>(BinOp::Sub, std::minus<TypeParam>()); }
TYPED_TEST(BinaryTest, Mul) { check_binary<TypeParam>(BinOp::Mul, std::multiplies<TypeParam>()); }
TYPED_TEST(BinaryTest, Div) { check_binary<TypeParam>(BinOp::Div, std::divides<TypeParam>()); }

TEST(BinaryEdges, ExactIntegerDivision) {
  std::vector<int32_t> a = {std::numeric_limits<int32_t>::max(), -2147483647,
                           16777217, -16777217, -7, 7};
  std::vector<int32_t> b = {3, 3, 1, 1, 3, -3}, expected(a.size());
  scalar::binary(a.data(), b.data(), expected.data(), a.size(), std::divides<int32_t>{});
  auto out = gpu_math::binary(gpu().load_1d(a), gpu().load_1d(b), BinOp::Div, 8);
  check_arrays(expected, out.store(), 0);
}

template <typename T> class ReduceTest : public GPUTest<T> {};
TYPED_TEST_SUITE(ReduceTest, Types);
TYPED_TEST(ReduceTest, SumAndMean) {
  using T = TypeParam;
  double tol = std::is_same_v<T, float> ? 1e-4 : 1e-10;
  if (std::is_integral_v<T>) tol = 0;
  auto lengths = sizes;
  lengths.push_back(1000003);
  for (size_t n : lengths) {
    auto [a, b] = make_test_data<T>(42, n);
    double expected = scalar::sum<double>(a.data(), n);
    auto x = gpu().load_1d(a);
    for (size_t local : blocks) {
      if (!gpu().supports_block(local)) continue;
      SCOPED_TRACE(::testing::Message() << "n=" << n << " local=" << local);
      EXPECT_NEAR(expected, double(gpu_math::sum(x, local)), tol * std::max(1.0, std::abs(expected)));
      if (n) EXPECT_NEAR(expected / n, gpu_math::mean(x, local),
                         tol * std::max(1.0, std::abs(expected / n)));
      else EXPECT_THROW(gpu_math::mean(x, local), std::invalid_argument);
    }
  }
}
TYPED_TEST(ReduceTest, SignedAndCancellation) {
  using T = TypeParam;
  std::vector<T> a(100003);
  for (size_t i = 0; i < a.size(); ++i) a[i] = T(int(i % 31) - 15) / T(4);
  const double expected = scalar::sum<double>(a.data(), a.size());
  auto x = gpu().load_1d(a);
  for (size_t local : blocks) {
    if (!gpu().supports_block(local)) continue;
    EXPECT_EQ(expected, double(gpu_math::sum(x, local)));
  }
}
TEST(ReduceEdges, Int64Accumulator) {
  const std::vector<int32_t> a(100003, 2000000000);
  auto x = gpu().load_1d(a);
  EXPECT_EQ(gpu_math::sum(x, 64), int64_t(2000000000) * a.size());
  EXPECT_THROW(gpu_math::sum(x, 1), std::invalid_argument);
  EXPECT_THROW(gpu_math::sum(x, 3), std::invalid_argument);
}

template <typename T> class ActivationTest : public GPUTest<T> {};
TYPED_TEST_SUITE(ActivationTest, Types);
template <typename T, class Op>
void check_activation(Act act, Op scalar_op) {
  using R = gpu_math::activation_t<T>;
  for (size_t n : sizes) {
    auto [x, unused] = make_test_data<T>(42, n);
    std::vector<R> real(n), expected(n);
    for (size_t i = 0; i < n; ++i) {
      if constexpr (std::is_integral_v<T>) x[i] = x[i] % 21 - 10;
      else x[i] = 20 * x[i] - 10;
      real[i] = R(x[i]);
    }
    scalar::unary(real.data(), expected.data(), n, scalar_op);
    auto in = gpu().load_1d(x);
    for (size_t local : blocks) {
      if (!gpu().supports_block(local)) continue;
      check_arrays(expected, gpu_math::activation(in, act, local).store(),
                   std::is_same_v<R, float> ? 1e-5 : 1e-12);
    }
  }
}
TYPED_TEST(ActivationTest, Silu) { check_activation<TypeParam>(Act::Silu, scalar::Silu{}); }
TYPED_TEST(ActivationTest, Gelu) { check_activation<TypeParam>(Act::Gelu, scalar::Gelu{}); }
TYPED_TEST(ActivationTest, LargeFiniteInputs) {
  using T = TypeParam;
  using R = gpu_math::activation_t<T>;
  std::vector<T> x = {T(-1000), T(-100), T(-10), T(0), T(10), T(100), T(1000)};
  std::vector<R> real(x.begin(), x.end()), expected(x.size());
  auto in = gpu().load_1d(x);
  scalar::unary(real.data(), expected.data(), x.size(), scalar::Silu{});
  check_arrays(expected, gpu_math::activation(in, Act::Silu, 8).store(), 1e-5);
  scalar::unary(real.data(), expected.data(), x.size(), scalar::Gelu{});
  check_arrays(expected, gpu_math::activation(in, Act::Gelu, 8).store(), 1e-5);
}

template <typename T> class MatmulTest : public GPUTest<T> {};
TYPED_TEST_SUITE(MatmulTest, Types);
TYPED_TEST(MatmulTest, MatchesScalar) {
  using T = TypeParam;
  for (size_t n : {1, 3, 8, 17, 64, 100, 129}) {
    std::vector<T> a(n * n), b(n * n);
    for (size_t i = 0; i < n * n; ++i) {
      a[i] = T(i % 7) - 3;
      b[i] = T(i % 5) - 2;
    }
    std::vector<T> expected(n * n);
    scalar::matmul(a.data(), b.data(), expected.data(), n);
    auto x = gpu().load_1d(a), y = gpu().load_1d(b);
    for (size_t tile : {8, 16, 32}) {
      if (!gpu().supports_tile(tile, sizeof(T))) continue;
      SCOPED_TRACE(::testing::Message() << "n=" << n << " tile=" << tile);
      for (bool tiled : {false, true})
        check_arrays(expected, gpu_math::matmul(x, y, n, n, n, tile, tiled).store(), 0);
    }
  }
}
TYPED_TEST(MatmulTest, RectangularAndZeroDimensions) {
  using T = TypeParam;
  for (auto [m, n, k] : {std::tuple<size_t, size_t, size_t>{7, 19, 13},
                         {17, 5, 33}, {0, 5, 3}, {5, 0, 3}, {3, 5, 0}}) {
    auto [a, unused] = make_test_data<T>(42, m * k);
    auto [b, unused2] = make_test_data<T>(43, k * n);
    if constexpr (std::is_integral_v<T>) {
      for (auto &v : a) v = v % 7 - 3;
      for (auto &v : b) v = v % 5 - 2;
    }
    std::vector<T> expected(m * n, 0);
    for (size_t i = 0; i < m; ++i)
      for (size_t x = 0; x < k; ++x)
        for (size_t j = 0; j < n; ++j) expected[i*n+j] += a[i*k+x] * b[x*n+j];
    auto x = gpu().load_1d(a), y = gpu().load_1d(b);
    for (bool tiled : {false, true})
      check_arrays(expected, gpu_math::matmul(x, y, m, n, k, 8, tiled).store(),
                   std::is_same_v<T, float> ? 1e-5 : (std::is_same_v<T, double> ? 1e-12 : 0));
  }
}

TEST(API, ValidationAndQueueOrder) {
  auto x = gpu().load_1d<float>({1, 2, 3});
  auto y = gpu().load_1d<float>({2, 3, 4});
  auto z = gpu_math::binary(x, y, BinOp::Add, 8);
  auto t = gpu_math::binary(z, y, BinOp::Mul, 8);
  check_arrays(std::vector<float>{6, 15, 28}, t.store(), 0);
  gpu_math::binary(x, y, x, BinOp::Add, 8);
  check_arrays(std::vector<float>{3, 5, 7}, x.store(), 0);
  auto short_y = gpu().load_1d<float>({1});
  EXPECT_THROW(gpu_math::binary(x, short_y, BinOp::Add), std::invalid_argument);
  EXPECT_THROW(gpu_math::binary(x, y, BinOp::Add, 0), std::invalid_argument);
  EXPECT_THROW(gpu_math::matmul(x, y, 2, 2, 2), std::invalid_argument);
  EXPECT_THROW(gpu_math::activation(x, short_y, Act::Silu), std::invalid_argument);
  auto square = gpu().load_1d<float>({1, 2, 3, 4});
  EXPECT_THROW(gpu_math::matmul(square, square, square, 2, 2, 2, 8), std::invalid_argument);
  gpu_math::GPUManager other;
  auto other_x = other.load_1d<float>({1, 2, 3});
  EXPECT_THROW(gpu_math::binary(x, other_x, BinOp::Add), std::invalid_argument);
  auto surviving = [] {
    gpu_math::GPUManager temporary;
    return temporary.load_1d<float>({5, 6});
  }();
  check_arrays(std::vector<float>{5, 6}, surviving.store(), 0);
}

TEST(API, Profiling) {
  auto x = gpu().load_1d<float>({1, 2, 3}), y = gpu().load_1d<float>({2, 3, 4});
  gpu().begin_profile();
  auto z = gpu_math::binary(x, y, BinOp::Add, 8);
  EXPECT_GT(gpu().end_profile_ms(), 0);
  EXPECT_THROW(gpu().end_profile_ms(), std::logic_error);
}
