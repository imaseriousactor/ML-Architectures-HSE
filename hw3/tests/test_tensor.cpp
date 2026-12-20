#include <gtest/gtest.h>
#include "tensor/tensor.hpp"
#include "backend/backend.hpp"
#include "dispatch/dispatcher.hpp"
#include <cstdlib>

template <typename T>
class TensorTest : public ::testing::Test {};
using Types = ::testing::Types<int32_t, float, double>;
TYPED_TEST_SUITE(TensorTest, Types);
template <typename T>
void check_tensor(device_t device) {
    auto a = Tensor::from_vector(std::vector<T>{2, 4, 6, 8}, Shape{2, 2}, device);
    auto b = Tensor::from_vector(std::vector<T>{1, 2, 3, 4}, Shape{2, 2}, device);
    EXPECT_EQ((a + b).template values<T>(), (std::vector<T>{3, 6, 9, 12}));
    EXPECT_EQ((a - b).template values<T>(), (std::vector<T>{1, 2, 3, 4}));
    EXPECT_EQ((a * b).template values<T>(), (std::vector<T>{2, 8, 18, 32}));
    EXPECT_EQ((a / b).template values<T>(), (std::vector<T>{2, 2, 2, 2}));
    EXPECT_EQ(a.sum().template values<T>(), (std::vector<T>{20}));
    EXPECT_EQ(a.matmul(b).template values<T>(), (std::vector<T>{14, 20, 30, 44}));
    auto x = Tensor::from_vector(std::vector<T>{1, 2, 3, 4, 5, 6}, Shape{2, 3}, device);
    auto y = Tensor::from_vector(std::vector<T>{1, 2, 3}, Shape{3, 1}, device);
    EXPECT_EQ(x.matmul(y).template values<T>(), (std::vector<T>{14, 32}));
    EXPECT_THROW(a + x, std::runtime_error);
}

TYPED_TEST(TensorTest, CPU) {
    check_tensor<TypeParam>(device_t::CPU);
}

TYPED_TEST(TensorTest, GPU) {
    if (!std::getenv("HW3_TEST_GPU"))
        GTEST_SKIP() << "Set HW3_TEST_GPU=1";
    ASSERT_TRUE(gpu_manager().is_gpu());
    check_tensor<TypeParam>(device_t::GPU);
    auto a = Tensor::from_values<TypeParam>({1, 2, 3}, Shape{3});
    EXPECT_EQ(a.to(device_t::GPU).to(device_t::CPU).template values<TypeParam>(),
              a.template values<TypeParam>());
}

TEST(Layout, Shape) {
    Shape s{2, 3, 4};
    EXPECT_EQ(s.numel(), 24);
    EXPECT_EQ(s.dim(-1), 4);
    TensorLayout l(s);
    EXPECT_EQ(l.idxravel({1, 2, 3}), 23);
}
