from foundations.activations import Identity, ReLU, Tanh
from foundations.engine import Value


def test_tanh_applies_tanh() -> None:
    assert Tanh().apply(Value(0.0)).data == 0.0


def test_relu_clips_negative_values() -> None:
    assert ReLU().apply(Value(-2.0)).data == 0.0
    assert ReLU().apply(Value(3.0)).data == 3.0


def test_identity_returns_the_same_value() -> None:
    x = Value(1.5)

    assert Identity().apply(x) is x