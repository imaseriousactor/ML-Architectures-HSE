cmake_minimum_required(VERSION 3.20)
project(hw3 CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
find_package(hwy REQUIRED)
find_package(TBB REQUIRED)
find_package(OpenCL REQUIRED)
find_path(OPENCL_HPP_INCLUDE_DIR CL/opencl.hpp HINTS ${OpenCL_INCLUDE_DIRS} REQUIRED)

set(HW1 ${CMAKE_CURRENT_SOURCE_DIR}/../hw1)
set(HW2 ${CMAKE_CURRENT_SOURCE_DIR}/../hw2)

add_library(cpu_ops STATIC ${HW1}/ops.cpp)
target_include_directories(cpu_ops PRIVATE ${HW1})
target_link_libraries(cpu_ops PUBLIC hwy::hwy TBB::tbb)

file(READ "${HW2}/kernels.cl" KERNEL_SOURCE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${HW2}/kernels.cl")
configure_file(${HW2}/kernel_source.h.in kernel_source.h @ONLY)

add_library(gpu_ops STATIC ${HW2}/ops.cpp ${HW2}/common/devices.cpp)
target_include_directories(gpu_ops PRIVATE
    ${HW2}
    ${CMAKE_CURRENT_BINARY_DIR}
    ${OPENCL_HPP_INCLUDE_DIR}
)
target_link_libraries(gpu_ops PRIVATE OpenCL::OpenCL)
target_compile_definitions(gpu_ops PRIVATE
    CL_HPP_TARGET_OPENCL_VERSION=120
    CL_HPP_MINIMUM_OPENCL_VERSION=120
    CL_HPP_ENABLE_EXCEPTIONS
)

add_library(tensor STATIC
    tensor/tensor.cpp
    backend/cpu.cpp
    backend/gpu.cpp
    autograd/variable.cpp
    autograd/operations.cpp
)
target_include_directories(tensor PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/backend
)
target_link_libraries(tensor PUBLIC cpu_ops gpu_ops)

set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.17.0
)
FetchContent_MakeAvailable(googletest)

add_executable(tests tests/test_tensor.cpp tests/test_autograd.cpp)
target_link_libraries(tests PRIVATE tensor GTest::gtest_main)
enable_testing()
add_test(NAME correctness COMMAND tests)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG QUIET)

if(NOT pybind11_FOUND)
    FetchContent_Declare(pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v2.13.6
    )
    FetchContent_MakeAvailable(pybind11)
endif()

pybind11_add_module(hw3_tensor python/bindings.cpp)
target_link_libraries(hw3_tensor PRIVATE tensor)
