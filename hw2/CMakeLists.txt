cmake_minimum_required(VERSION 3.20)
project(hw2_gpu CXX)

include(FetchContent)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCL REQUIRED)
find_path(OPENCL_HPP_INCLUDE_DIR CL/opencl.hpp HINTS ${OpenCL_INCLUDE_DIRS} REQUIRED)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(googlebenchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git GIT_TAG v1.9.5)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git GIT_TAG v1.17.0)
FetchContent_MakeAvailable(googlebenchmark googletest)

# Исходник ядер встраивается в библиотеку: запуск не зависит от cwd.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/kernels.cl" KERNEL_SOURCE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS kernels.cl)
configure_file(kernel_source.h.in kernel_source.h @ONLY)

add_library(ops ops.cpp common/devices.cpp)
target_include_directories(ops PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${OPENCL_HPP_INCLUDE_DIR})
target_link_libraries(ops PRIVATE OpenCL::OpenCL)
target_compile_definitions(ops PRIVATE CL_HPP_TARGET_OPENCL_VERSION=120
  CL_HPP_MINIMUM_OPENCL_VERSION=120 CL_HPP_ENABLE_EXCEPTIONS)

add_executable(tests tests.cpp)
target_link_libraries(tests PRIVATE ops GTest::gtest_main)
enable_testing()
add_test(NAME correctness COMMAND tests)
add_executable(benchmarks benchmarks.cpp)
target_link_libraries(benchmarks PRIVATE ops benchmark::benchmark)
add_executable(example example.cpp)
target_link_libraries(example PRIVATE ops)
