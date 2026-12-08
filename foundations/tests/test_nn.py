import random

import pytest

from foundations.activations import Identity, Tanh
from foundations.engine import Value
from foundations.nn import Layer, Module, Neuron, MLP


class TwoParameters(Module):
    def __init__(self) -> None:
        self.a = Value(1.0)
        self.b = Value(2.0)

    def parameters(self) -> list[Value]:
        return [self.a, self.b]


def test_zero_grad_resets_every_parameter() -> None:
    module = TwoParameters()
    (module.a * module.b).backward()
    module.zero_grad()

    assert module.a.grad == 0.0
    assert module.b.grad == 0.0

def test_neuron_has_one_weight_per_input_plus_a_bias() -> None:
    neuron = Neuron(3, random.Random(0), Tanh())

    assert len(neuron.parameters()) == 4


def test_identity_neuron_computes_weighted_sum_plus_bias() -> None:
    neuron = Neuron(2, random.Random(0), Identity())
    neuron.weights[0].data = 2.0
    neuron.weights[1].data = -1.0
    neuron.bias.data = 0.5
    out = neuron([Value(3.0), Value(4.0)])

    assert out.data == 2.5


def test_tanh_neuron_applies_the_activation() -> None:
    neuron = Neuron(1, random.Random(0), Tanh())
    neuron.weights[0].data = 1.0
    neuron.bias.data = 1.0
    out = neuron([Value(0.0)])

    assert out.data == pytest.approx(0.7615941559557649)


def test_same_seed_gives_same_weights() -> None:
    first = Neuron(3, random.Random(42), Tanh())
    second = Neuron(3, random.Random(42), Tanh())

    assert [w.data for w in first.weights] == [w.data for w in second.weights]

def test_layer_returns_one_output_per_neuron() -> None:
    layer = Layer(3, 4, random.Random(0), Tanh())
    outputs = layer([Value(1.0), Value(2.0), Value(3.0)])

    assert len(outputs) == 4


def test_layer_collects_parameters_from_every_neuron() -> None:
    layer = Layer(3, 4, random.Random(0), Tanh())

    assert len(layer.parameters()) == 4 * (3 + 1)

def test_mlp_chains_layers_to_the_requested_output_size() -> None:
    mlp = MLP(3, [4, 4, 1], random.Random(0), Tanh(), Identity())
    outputs = mlp([Value(1.0), Value(2.0), Value(3.0)])

    assert len(outputs) == 1


def test_mlp_collects_parameters_from_every_layer() -> None:
    mlp = MLP(3, [4, 4, 1], random.Random(0), Tanh(), Identity())

    assert len(mlp.parameters()) == 4 * (3 + 1) + 4 * (4 + 1) + 1 * (4 + 1)