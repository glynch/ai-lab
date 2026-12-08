import pytest

from foundations.engine import Value
from foundations.losses import MeanSquaredError


def test_mean_squared_error_value_and_gradients() -> None:
    predictions = [Value(1.0), Value(3.0)]
    loss = MeanSquaredError()(predictions, [0.0, 1.0])
    loss.backward()

    assert loss.data == 2.5
    assert predictions[0].grad == 1.0
    assert predictions[1].grad == 2.0


def test_mean_squared_error_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        MeanSquaredError()([Value(1.0)], [0.0, 1.0])