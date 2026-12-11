from collections.abc import Callable

import numpy as np
import pytest

from tensors.tensor import FloatArray, Tensor

EPS = 1e-6


def check_gradient(build: Callable[[Tensor], Tensor], x: FloatArray) -> None:
    """Compare the backward pass with a finite-difference estimate of the same gradient.

    The estimate nudges each element of x up and down by EPS and measures how the summed
    output changes. It is slow but needs no calculus, so it is an independent check.
    """
    tensor = Tensor(x.copy())
    build(tensor).sum().backward()

    expected = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        plus, minus = x.copy(), x.copy()
        plus[index] += EPS
        minus[index] -= EPS
        change = build(Tensor(plus)).sum().data - build(Tensor(minus)).sum().data
        expected[index] = change / (2 * EPS)

    np.testing.assert_allclose(tensor.grad, expected, rtol=1e-5, atol=1e-7)


RNG = np.random.default_rng(0)


def test_data_is_converted_to_float64_by_default() -> None:
    assert Tensor([1, 2, 3]).data.dtype == np.float64


def test_a_float32_array_keeps_its_dtype() -> None:
    assert Tensor(np.ones(2, dtype=np.float32)).data.dtype == np.float32


def test_an_explicit_integer_dtype_is_rejected() -> None:
    with pytest.raises(TypeError, match="floating"):
        Tensor([1, 2], dtype=np.int32)


def test_operations_keep_float32_for_data_and_gradients() -> None:
    x = Tensor(np.ones((2, 2), dtype=np.float32))

    y = (((x * 2.0 + 1.0) @ x) ** 2 / 3).tanh().relu()
    y.sum().backward()

    assert y.data.dtype == np.float32
    assert x.grad.dtype == np.float32


def test_grad_starts_at_zero_with_the_shape_of_data() -> None:
    x = Tensor(np.ones((3, 2)))

    assert x.grad.shape == (3, 2)
    assert not x.grad.any()


def test_shape_is_the_shape_of_the_data() -> None:
    assert Tensor(np.zeros((3, 2))).shape == (3, 2)


def test_reflected_operators_accept_a_number_on_the_left() -> None:
    t = Tensor(4.0)

    assert (1.0 + t).data == 5.0
    assert (10.0 - t).data == 6.0
    assert (3.0 * t).data == 12.0
    assert (8.0 / t).data == 2.0


def test_negation_and_subtraction() -> None:
    a = Tensor([1.0, -2.0])

    np.testing.assert_array_equal((-a).data, [-1.0, 2.0])
    np.testing.assert_array_equal((a - Tensor([1.0, 1.0])).data, [0.0, -3.0])


def test_a_tensor_used_twice_accumulates_its_gradient() -> None:
    x = Tensor([1.0, 2.0, 3.0])

    (x * x).sum().backward()

    np.testing.assert_array_equal(x.grad, [2.0, 4.0, 6.0])


def test_add_gradient() -> None:
    x = RNG.normal(size=(3, 4))
    other = RNG.normal(size=(3, 4))

    check_gradient(lambda t: t + Tensor(other), x)


def test_multiply_gradient_for_both_inputs() -> None:
    a = RNG.normal(size=(3, 4))
    b = RNG.normal(size=(3, 4))

    check_gradient(lambda t: t * Tensor(b), a)
    check_gradient(lambda t: Tensor(a) * t, b)


def test_power_gradient() -> None:
    x = np.array([0.5, 1.0, 2.0])

    check_gradient(lambda t: t**3, x)
    check_gradient(lambda t: t**-1, x)


def test_division_gradient_for_both_inputs() -> None:
    numerator = np.array([1.0, -2.0, 3.0])
    denominator = np.array([0.5, 1.5, 2.0])

    check_gradient(lambda t: t / Tensor(denominator), numerator)
    check_gradient(lambda t: Tensor(numerator) / t, denominator)


def test_a_bias_broadcast_over_a_batch_gets_its_gradient_summed() -> None:
    x = Tensor(np.zeros((3, 4)))
    bias = Tensor(np.zeros(4))

    (x + bias).sum().backward()

    assert x.grad.shape == (3, 4)
    assert bias.grad.shape == (4,)
    np.testing.assert_array_equal(bias.grad, [3.0, 3.0, 3.0, 3.0])


def test_axes_of_size_one_are_summed_back_to_size_one() -> None:
    column = Tensor(np.zeros((3, 1)))
    row = Tensor(np.zeros((1, 4)))

    (column + row).sum().backward()

    assert column.grad.shape == (3, 1)
    assert row.grad.shape == (1, 4)
    np.testing.assert_array_equal(column.grad, np.full((3, 1), 4.0))
    np.testing.assert_array_equal(row.grad, np.full((1, 4), 3.0))


def test_a_broadcast_multiply_gradient() -> None:
    batch = RNG.normal(size=(3, 4))
    scale = RNG.normal(size=(4,))

    check_gradient(lambda t: Tensor(batch) * t, scale)
    check_gradient(lambda t: t * Tensor(scale), batch)


def test_matmul_values_and_shape() -> None:
    a = Tensor(np.arange(6.0).reshape(2, 3))
    b = Tensor(np.arange(12.0).reshape(3, 4))

    product = a @ b

    assert product.shape == (2, 4)
    np.testing.assert_array_equal(product.data, a.data @ b.data)


def test_matmul_gradients_match_the_formulas() -> None:
    a = Tensor(RNG.normal(size=(2, 3)))
    b = Tensor(RNG.normal(size=(3, 4)))

    (a @ b).sum().backward()

    ones = np.ones((2, 4))
    np.testing.assert_allclose(a.grad, ones @ b.data.T)
    np.testing.assert_allclose(b.grad, a.data.T @ ones)


def test_matmul_gradient_for_both_inputs() -> None:
    a = RNG.normal(size=(2, 3))
    b = RNG.normal(size=(3, 4))

    check_gradient(lambda t: t @ Tensor(b), a)
    check_gradient(lambda t: Tensor(a) @ t, b)


def test_matmul_with_a_batch_dimension_sums_the_shared_matrix_gradient() -> None:
    batch = RNG.normal(size=(5, 2, 3))
    shared = RNG.normal(size=(3, 4))

    assert (Tensor(batch) @ Tensor(shared)).shape == (5, 2, 4)
    check_gradient(lambda t: Tensor(batch) @ t, shared)
    check_gradient(lambda t: t @ Tensor(shared), batch)


def test_matmul_rejects_one_dimensional_inputs() -> None:
    with pytest.raises(ValueError, match="2 dimensions"):
        _ = Tensor(np.ones(3)) @ Tensor(np.ones((3, 2)))


def test_sum_values() -> None:
    t = Tensor(np.arange(6.0).reshape(2, 3))

    assert t.sum().data == 15.0
    np.testing.assert_array_equal(t.sum(axis=0).data, [3.0, 5.0, 7.0])
    assert t.sum(axis=1, keepdims=True).shape == (2, 1)


def test_sum_gradient_over_all_axes_and_over_one_axis() -> None:
    x = RNG.normal(size=(2, 3))

    check_gradient(lambda t: t.sum(), x)
    check_gradient(lambda t: t.sum(axis=1) * Tensor([1.0, 3.0]), x)
    check_gradient(lambda t: t.sum(axis=0, keepdims=True) * Tensor([[1.0, 2.0, 3.0]]), x)


def test_mean_values() -> None:
    t = Tensor(np.arange(6.0).reshape(2, 3))

    assert t.mean().data == 2.5
    np.testing.assert_array_equal(t.mean(axis=0, keepdims=True).data, [[1.5, 2.5, 3.5]])


def test_mean_gradient_is_one_over_the_count() -> None:
    t = Tensor(np.arange(6.0).reshape(2, 3))

    t.mean().backward()

    np.testing.assert_allclose(t.grad, np.full((2, 3), 1 / 6))


def test_tanh_gradient() -> None:
    check_gradient(lambda t: t.tanh(), RNG.normal(size=(3, 4)))


def test_relu_clips_negatives_and_blocks_their_gradient() -> None:
    t = Tensor([-1.0, 2.0])

    out = t.relu()
    out.sum().backward()

    np.testing.assert_array_equal(out.data, [0.0, 2.0])
    np.testing.assert_array_equal(t.grad, [0.0, 1.0])


def test_relu_gradient() -> None:
    check_gradient(lambda t: t.relu(), np.array([-2.0, -0.5, 0.5, 3.0]))


def test_backward_needs_a_single_value() -> None:
    with pytest.raises(ValueError, match="single-value"):
        Tensor([1.0, 2.0]).backward()


def test_topological_order_puts_every_node_after_its_inputs() -> None:
    a = Tensor(2.0)
    b = Tensor(3.0)
    c = a * b
    d = c + a

    order = d.topological_order()

    assert order[-1] is d
    assert order.index(a) < order.index(c) < order.index(d)
    assert order.index(b) < order.index(c)


def test_a_small_network_layer_gradient() -> None:
    inputs = RNG.normal(size=(5, 3))
    weights = RNG.normal(size=(3, 2))
    bias = RNG.normal(size=(2,))

    check_gradient(lambda t: (Tensor(inputs) @ t + Tensor(bias)).tanh(), weights)
    check_gradient(lambda t: (Tensor(inputs) @ Tensor(weights) + t).tanh(), bias)