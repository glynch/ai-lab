import random
from abc import ABC, abstractmethod

from foundations.activations import Activation
from foundations.engine import Value


class Module(ABC):
    """Base class for anything that owns trainable parameters."""

    @abstractmethod
    def parameters(self) -> list[Value]:
        """Return every trainable Value this module owns, including those of submodules."""

    def zero_grad(self) -> None:
        """Reset the gradient of every parameter to zero."""
        for parameter in self.parameters():
            parameter.grad = 0.0

class Neuron(Module):
    """Computes activation(w . x + b)."""

    def __init__(self, n_inputs: int, rng: random.Random, activation: Activation) -> None:
        self.weights = [Value(rng.uniform(-1.0, 1.0)) for _ in range(n_inputs)]
        self.bias = Value(0.0)
        self.activation = activation

    def __call__(self, x: list[Value]) -> Value:
        weighted_sum = sum(
            (w * xi for w, xi in zip(self.weights, x, strict=True)),
            self.bias,
        )
        return self.activation.apply(weighted_sum)

    def parameters(self) -> list[Value]:
        return [*self.weights, self.bias]

class Layer(Module):
    """A row of neurons that all receive the same inputs."""

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        rng: random.Random,
        activation: Activation,
    ) -> None:
        self.neurons = [Neuron(n_inputs, rng, activation) for _ in range(n_outputs)]

    def __call__(self, x: list[Value]) -> list[Value]:
        return [neuron(x) for neuron in self.neurons]

    def parameters(self) -> list[Value]:
        return [p for neuron in self.neurons for p in neuron.parameters()]

class MLP(Module):
    """A multi-layer perceptron: layers applied one after another."""

    def __init__(
        self,
        n_inputs: int,
        layer_sizes: list[int],
        rng: random.Random,
        hidden_activation: Activation,
        output_activation: Activation,
    ) -> None:
        sizes = [n_inputs, *layer_sizes]
        last = len(layer_sizes) - 1
        self.layers = [
            Layer(
                sizes[i],
                sizes[i + 1],
                rng,
                output_activation if i == last else hidden_activation,
            )
            for i in range(len(layer_sizes))
        ]

    def __call__(self, x: list[Value]) -> list[Value]:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]