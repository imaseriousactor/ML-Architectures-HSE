#include <gtest/gtest.h>
#include "autograd/operations.hpp"
#include "backend/backend.hpp"
#include <cstdlib>

template <typename T>
void check_grad(device_t device) {
    Variable x(Tensor::from_vector(std::vector<T>{2, 4}, Shape{2}, device));
    Variable y(Tensor::from_vector(std::vector<T>{1, 2}, Shape{2}, device));
    auto z = (x * y + x / y - x + y).sum();
    z.backward();
    auto gx = x.grad().template values<T>(), gy = y.grad().template values<T>();
    EXPECT_NEAR(gx[0], 1, 1e-6);
    EXPECT_NEAR(gx[1], 1.5, 1e-6);
    EXPECT_NEAR(gy[0], 1, 1e-6);
    EXPECT_NEAR(gy[1], 4, 1e-6);
    auto shared = x * x;
    (shared + shared).sum().backward();
    EXPECT_EQ(x.grad().template values<T>(), (std::vector<T>{8, 16}));
}

TEST(Autograd, CPU) {
    check_grad<float>(device_t::CPU);
    check_grad<double>(device_t::CPU);
}

TEST(Autograd, GPU) {
    if (!std::getenv("HW3_TEST_GPU"))
        GTEST_SKIP() << "Set HW3_TEST_GPU=1";
    ASSERT_TRUE(gpu_manager().is_gpu());
    check_grad<float>(device_t::GPU);
    check_grad<double>(device_t::GPU);
}
