import numpy as np

from tensors.optim import SGD
from tensors.tensor import Tensor


def test_sgd_moves_each_element_against_its_gradient() -> None:
    parameter = Tensor([1.0, 2.0])
    parameter.grad[:] = [0.5, 1.0]

    SGD([parameter], learning_rate=0.1).step()

    np.testing.assert_allclose(parameter.data, [0.95, 1.9])


def test_sgd_leaves_the_gradient_alone() -> None:
    parameter = Tensor([1.0])
    parameter.grad[:] = [3.0]

    SGD([parameter], learning_rate=0.1).step()

    np.testing.assert_array_equal(parameter.grad, [3.0])


def test_sgd_updates_every_parameter() -> None:
    a = Tensor([1.0])
    b = Tensor([[2.0, 3.0]])
    a.grad[:] = 1.0
    b.grad[:] = 1.0

    SGD([a, b], learning_rate=1.0).step()

    np.testing.assert_array_equal(a.data, [0.0])
    np.testing.assert_array_equal(b.data, [[1.0, 2.0]])


def test_sgd_keeps_float32() -> None:
    parameter = Tensor(np.ones(2, dtype=np.float32))
    parameter.grad[:] = 1.0

    SGD([parameter], learning_rate=0.1).step()

    assert parameter.data.dtype == np.float32