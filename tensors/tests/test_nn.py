import numpy as np

from tensors.activations import Identity, ReLU, Tanh
from tensors.nn import MLP, Linear
from tensors.tensor import Tensor


def test_linear_output_shape_is_batch_by_outputs() -> None:
    layer = Linear(3, 4, np.random.default_rng(0), Identity())

    assert layer(Tensor(np.ones((5, 3)))).shape == (5, 4)


def test_linear_computes_x_times_weights_plus_bias() -> None:
    layer = Linear(2, 2, np.random.default_rng(0), Identity())
    layer.bias.data[:] = [10.0, 20.0]
    x = np.array([[1.0, 2.0], [3.0, 4.0]])

    np.testing.assert_allclose(layer(Tensor(x)).data, x @ layer.weights.data + [10.0, 20.0])


def test_linear_applies_its_activation() -> None:
    layer = Linear(2, 3, np.random.default_rng(0), ReLU())

    assert (layer(Tensor(np.random.default_rng(1).normal(size=(6, 2)))).data >= 0).all()


def test_linear_parameters_are_the_weights_and_the_bias() -> None:
    layer = Linear(3, 4, np.random.default_rng(0), Identity())

    assert layer.parameters() == [layer.weights, layer.bias]
    assert layer.weights.shape == (3, 4)
    assert layer.bias.shape == (4,)


def test_weights_start_in_range_and_the_bias_at_zero() -> None:
    layer = Linear(10, 10, np.random.default_rng(0), Identity())

    assert (np.abs(layer.weights.data) <= 1.0).all()
    assert not layer.bias.data.any()


def test_the_same_seed_gives_the_same_weights() -> None:
    a = Linear(3, 3, np.random.default_rng(7), Identity())
    b = Linear(3, 3, np.random.default_rng(7), Identity())

    np.testing.assert_array_equal(a.weights.data, b.weights.data)


def test_mlp_builds_layers_from_sizes() -> None:
    model = MLP(3, [4, 2], np.random.default_rng(0), Tanh(), Identity())

    assert [layer.weights.shape for layer in model.layers] == [(3, 4), (4, 2)]


def test_mlp_uses_the_output_activation_on_the_last_layer_only() -> None:
    model = MLP(3, [4, 2], np.random.default_rng(0), Tanh(), Identity())

    assert isinstance(model.layers[0].activation, Tanh)
    assert isinstance(model.layers[1].activation, Identity)


def test_mlp_collects_every_parameter() -> None:
    model = MLP(3, [4, 2], np.random.default_rng(0), Tanh(), Identity())

    assert len(model.parameters()) == 4
    assert sum(p.data.size for p in model.parameters()) == 3 * 4 + 4 + 4 * 2 + 2


def test_mlp_output_shape() -> None:
    model = MLP(3, [4, 1], np.random.default_rng(0), Tanh(), Identity())

    assert model(Tensor(np.ones((7, 3)))).shape == (7, 1)


def test_backward_fills_every_parameter_gradient() -> None:
    model = MLP(3, [4, 1], np.random.default_rng(0), Tanh(), Identity())

    model(Tensor(np.random.default_rng(1).normal(size=(5, 3)))).sum().backward()

    for parameter in model.parameters():
        assert parameter.grad.any()


def test_zero_grad_clears_every_gradient() -> None:
    model = MLP(3, [4, 1], np.random.default_rng(0), Tanh(), Identity())
    model(Tensor(np.ones((5, 3)))).sum().backward()

    model.zero_grad()

    for parameter in model.parameters():
        assert not parameter.grad.any()


def test_a_float32_model_keeps_float32_parameters_and_outputs() -> None:
    model = MLP(3, [4, 1], np.random.default_rng(0), Tanh(), Identity(), dtype=np.float32)
    out = model(Tensor(np.ones((2, 3), dtype=np.float32)))

    assert out.data.dtype == np.float32
    assert all(p.data.dtype == np.float32 for p in model.parameters())