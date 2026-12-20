import os
import unittest
import torch
import hw3_tensor as h


class TestGrad(unittest.TestCase):
    def check_grad(self, device, dtype, torch_dtype):
        x = h.Variable(h.Tensor.from_values([2.0, 4.0], [2], dtype, device))
        y = h.Variable(h.Tensor.from_values([1.0, 2.0], [2], dtype, device))
        z = (x * y + x / y - x + y).sum()
        z.backward()
        tx = torch.tensor([2.0, 4.0], dtype=torch_dtype, requires_grad=True)
        ty = torch.tensor([1.0, 2.0], dtype=torch_dtype, requires_grad=True)
        tz = (tx * ty + tx / ty - tx + ty).sum()
        tz.backward()
        torch.testing.assert_close(torch.tensor(x.grad().values(), dtype=torch_dtype), tx.grad)
        torch.testing.assert_close(torch.tensor(y.grad().values(), dtype=torch_dtype), ty.grad)
        self.assertAlmostEqual(z.data().values()[0], tz.item())

    def test_cpu(self):
        self.check_grad(h.Device.CPU, h.DType.Float32, torch.float32)
        self.check_grad(h.Device.CPU, h.DType.Float64, torch.float64)

    @unittest.skipUnless(os.getenv("HW3_TEST_GPU"), "Set HW3_TEST_GPU=1")
    def test_gpu(self):
        self.check_grad(h.Device.GPU, h.DType.Float32, torch.float32)
        self.check_grad(h.Device.GPU, h.DType.Float64, torch.float64)


if __name__ == "__main__":
    unittest.main()
