import numpy as np

from tensors.activations import Identity, ReLU, Tanh
from tensors.tensor import Tensor


def test_tanh_applies_to_every_element() -> None:
    x = Tensor([[-1.0, 0.0], [0.5, 2.0]])

    np.testing.assert_allclose(Tanh().apply(x).data, np.tanh(x.data))


def test_relu_clips_negatives_in_every_row() -> None:
    x = Tensor([[-1.0, 2.0], [3.0, -4.0]])

    np.testing.assert_array_equal(ReLU().apply(x).data, [[0.0, 2.0], [3.0, 0.0]])


def test_identity_returns_the_same_tensor() -> None:
    x = Tensor([1.0, 2.0])

    assert Identity().apply(x) is x


def test_gradients_flow_through_an_activation() -> None:
    x = Tensor([[-1.0, 0.5], [2.0, 0.0]])

    Tanh().apply(x).sum().backward()

    np.testing.assert_allclose(x.grad, 1 - np.tanh(x.data) ** 2)