from foundations.engine import Value
from foundations.optim import SGD


def test_sgd_moves_parameters_against_their_gradient() -> None:
    a = Value(1.0)
    b = Value(2.0)
    a.grad = 4.0
    b.grad = -2.0
    SGD([a, b], learning_rate=0.5).step()

    assert a.data == -1.0
    assert b.data == 3.0