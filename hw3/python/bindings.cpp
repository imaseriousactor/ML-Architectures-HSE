#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/operators.h>
#include "autograd/operations.hpp"

namespace py = pybind11;

PYBIND11_MODULE(hw3_tensor, m) {
    py::enum_<dtype_t>(m, "DType")
        .value("Float32", dtype_t::Float32)
        .value("Float64", dtype_t::Float64)
        .value("Int32", dtype_t::Int32);
    py::enum_<device_t>(m, "Device")
        .value("CPU", device_t::CPU)
        .value("GPU", device_t::GPU);


    py::class_<Tensor>(m, "Tensor")
        .def_static(
            "from_values",
            [](const py::list &values, const coords_t &shape, dtype_t dtype, device_t device) {
                return DISPATCH_TYPE(dtype, [&]() {
                    return Tensor::from_vector(values.cast<std::vector<scalar_t>>(), Shape(shape),
                                               device);
                });
            },
            py::arg("values"), py::arg("shape"), py::arg("dtype") = dtype_t::Float32,
            py::arg("device") = device_t::CPU)
        .def("values",
             [](const Tensor &t) -> py::object {
                 return DISPATCH_TYPE(t.dtype(), [&]() -> py::object {
                     return py::cast(t.values<scalar_t>());
                 });
             })
        .def_property_readonly("shape", [](const Tensor &t) {
            return t.shape().dims();
        })
        .def_property_readonly("dtype", &Tensor::dtype)
        .def_property_readonly("device", &Tensor::device)
        .def("to", &Tensor::to)
        .def("sum", &Tensor::sum)
        .def("matmul", &Tensor::matmul)
        .def(py::self + py::self)
        .def(py::self - py::self)
        .def(py::self * py::self)
        .def(py::self / py::self);

    py::class_<Variable>(m, "Variable")
        .def(py::init<const Tensor &>())
        .def("to", &Variable::to)
        .def("sum", &Variable::sum)
        .def("backward", &Variable::backward)
        .def("zero_grad", &Variable::zero_grad)
        .def("data", &Variable::data, py::return_value_policy::copy)
        .def("grad", &Variable::grad, py::return_value_policy::copy)
        .def(py::self + py::self)
        .def(py::self - py::self)
        .def(py::self * py::self)
        .def(py::self / py::self);
}
