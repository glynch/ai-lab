import numpy as np
import pytest

from tensors.losses import MeanSquaredError
from tensors.tensor import Tensor


def test_mean_squared_error_value() -> None:
    predictions = Tensor([[1.0], [3.0]])
    targets = np.array([[0.0], [1.0]])

    assert MeanSquaredError()(predictions, targets).data == 2.5


def test_the_gradient_is_two_times_the_error_over_the_count() -> None:
    predictions = Tensor([[1.0], [3.0]])

    MeanSquaredError()(predictions, np.array([[0.0], [1.0]])).backward()

    np.testing.assert_allclose(predictions.grad, [[1.0], [2.0]])


def test_a_perfect_prediction_has_zero_loss() -> None:
    predictions = Tensor([[1.0], [2.0]])

    assert MeanSquaredError()(predictions, np.array([[1.0], [2.0]])).data == 0.0


def test_mismatched_shapes_are_rejected_instead_of_broadcast() -> None:
    predictions = Tensor(np.zeros((4, 1)))

    with pytest.raises(ValueError, match="shape"):
        MeanSquaredError()(predictions, np.zeros(4))


def test_a_float32_loss_stays_float32() -> None:
    predictions = Tensor(np.ones((2, 1), dtype=np.float32))

    loss = MeanSquaredError()(predictions, np.zeros((2, 1)))

    assert loss.data.dtype == np.float32