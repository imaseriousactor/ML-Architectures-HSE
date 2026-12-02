#include "ops.h"
#include <exception>
#include <iostream>
#include <vector>

int main() {
  try {
    gpu_math::GPUManager gpu_mgr;
    std::cout << gpu_mgr.device_info() << '\n';
    std::vector<float> x_data = {1, 2, 3, 4};
    std::vector<float> y_data = {5, 6, 7, 8};
    auto x_vec = gpu_mgr.load_1d(x_data);
    auto y_vec = gpu_mgr.load_1d(y_data);
    auto z = gpu_math::binary(x_vec, y_vec, gpu_math::BinOp::Add, 8);
    gpu_mgr.sync();
    for (auto v : z.store()) std::cout << v << ' ';
    std::cout << "\nsum: " << gpu_math::sum(z, 8)
              << ", mean: " << gpu_math::mean(z, 8) << '\n';
    auto c = gpu_math::matmul(x_vec, y_vec, 2, 2, 2, 8);
    for (auto v : c.store()) std::cout << v << ' ';
    std::cout << '\n';
  } catch (const std::exception &err) {
    std::cerr << err.what() << '\n';
    return 1;
  }
}
