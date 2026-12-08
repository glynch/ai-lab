import math
from collections.abc import Callable

import pytest

from foundations.engine import Value


def test_value_starts_as_a_leaf_with_zero_gradient() -> None:
    value = Value(2.0)

    assert value.data == 2.0
    assert value.grad == 0.0
    assert value._prev == set()

def test_add_backward_pushes_gradient_to_both_parents() -> None:
    a = Value(2.0)
    b = Value(3.0)
    out = a + b
    out.grad = 1.0
    out._backward()

    assert out.data == 5.0
    assert a.grad == 1.0
    assert b.grad == 1.0


def test_add_accumulates_gradient_when_a_value_is_used_twice() -> None:
    a = Value(2.0)
    out = a + a
    out.grad = 1.0
    out._backward()

    assert a.grad == 2.0

def test_mul_backward_gives_each_parent_the_others_value() -> None:
    a = Value(2.0)
    b = Value(3.0)
    out = a * b
    out.grad = 1.0
    out._backward()

    assert out.data == 6.0
    assert a.grad == 3.0
    assert b.grad == 2.0


def test_mul_accumulates_gradient_when_a_value_is_squared() -> None:
    a = Value(2.0)
    out = a * a
    out.grad = 1.0
    out._backward()

    assert a.grad == 4.0

def test_backward_applies_chain_rule_across_the_graph() -> None:
    a = Value(2.0)
    b = Value(3.0)
    out = a * b + a
    out.backward()

    assert out.data == 8.0
    assert a.grad == 4.0
    assert b.grad == 2.0

def test_operators_accept_plain_numbers_on_either_side() -> None:
    a = Value(3.0)
    out = 2 * a + 1
    out.backward()

    assert out.data == 7.0
    assert a.grad == 2.0

def test_subtraction_gives_negative_gradient_to_the_subtrahend() -> None:
    a = Value(5.0)
    b = Value(3.0)
    out = a - b
    out.backward()

    assert out.data == 2.0
    assert a.grad == 1.0
    assert b.grad == -1.0

def test_pow_applies_the_power_rule() -> None:
    a = Value(2.0)
    out = a**3
    out.backward()

    assert out.data == 8.0
    assert a.grad == 12.0

def test_division_gradients() -> None:
    a = Value(6.0)
    b = Value(3.0)
    out = a / b
    out.backward()

    assert out.data == pytest.approx(2.0)
    assert a.grad == pytest.approx(1 / 3)
    assert b.grad == pytest.approx(-6 / 9)

def test_tanh_gradient() -> None:
    a = Value(1.0)
    out = a.tanh()
    out.backward()

    assert out.data == pytest.approx(0.7615941559557649)
    assert a.grad == pytest.approx(0.41997434161402614)


def test_relu_passes_gradient_only_for_positive_input() -> None:
    positive = Value(3.0)
    negative = Value(-2.0)
    positive.relu().backward()
    negative.relu().backward()

    assert positive.grad == 1.0
    assert negative.grad == 0.0
def numerical_gradient(f: Callable[[float], float], x: float, h: float = 1e-6) -> float:
    """Estimate df/dx with a central difference, without using backprop."""
    return (f(x + h) - f(x - h)) / (2 * h)


def expression_value(x: Value) -> Value:
    return (x * x + 3 * x).tanh() / (x + 5)


def expression_float(x: float) -> float:
    return math.tanh(x * x + 3 * x) / (x + 5)


def test_backprop_matches_numerical_gradient() -> None:
    a = Value(0.3)
    out = expression_value(a)
    out.backward()

    expected = numerical_gradient(expression_float, 0.3)

    assert a.grad == pytest.approx(expected, rel=1e-5)