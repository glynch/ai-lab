"""A small neural network library built on the scalar `Value` engine.

The pieces nest: an `MLP` is a list of `Layer`s, a `Layer` is a row of `Neuron`s, and a
`Neuron` computes one weighted sum followed by an activation. Because every number is a
`Value`, calling an MLP builds a graph that `backward()` can differentiate.
"""

import random
from abc import ABC, abstractmethod

from foundations.activations import Activation
from foundations.engine import Value


class Module(ABC):
    """Base class for anything that owns trainable parameters.

    Python note: `ABC` marks an abstract base class. A subclass that does not implement
    every `@abstractmethod` cannot be instantiated, which is how Python enforces an
    interface. This plays the role of a Java abstract class.
    """

    @abstractmethod
    def parameters(self) -> list[Value]:
        """Return every trainable Value this module owns, including those of submodules."""

    def zero_grad(self) -> None:
        """Reset the gradient of every parameter to zero.

        Gradients accumulate (`+=`) in the engine, so they must be cleared before each
        new backward pass, otherwise the previous step's gradients are added in.
        """
        for parameter in self.parameters():
            parameter.grad = 0.0


class Neuron(Module):
    """Computes activation(w . x + b).

    A neuron takes a weighted sum of its inputs, adds a bias, and passes the result
    through a nonlinearity. Without the nonlinearity, stacking layers would collapse
    into a single linear function.
    """

    def __init__(self, n_inputs: int, rng: random.Random, activation: Activation) -> None:
        """Create a neuron with one weight per input and a bias.

        Weights start as small random numbers in -1 to 1. If all weights started equal,
        every neuron in a layer would compute the same thing and receive the same
        gradient, so they would never differ. The bias can safely start at zero. The
        random generator is passed in so that runs are reproducible from a seed.
        """
        self.weights = [Value(rng.uniform(-1.0, 1.0)) for _ in range(n_inputs)]
        self.bias = Value(0.0)
        self.activation = activation

    def __call__(self, x: list[Value]) -> Value:
        """Apply the neuron to inputs x and return its output as a new node.

        Python note: defining `__call__` lets you call the object like a function,
        so `neuron(x)` runs this method.
        """
        # `sum(items, start)` begins from `start`, so the bias is the first term added.
        # `strict=True` makes zip raise an error if the lengths differ, instead of
        # silently dropping the extra inputs.
        weighted_sum = sum(
            (w * xi for w, xi in zip(self.weights, x, strict=True)),
            self.bias,
        )
        return self.activation.apply(weighted_sum)

    def parameters(self) -> list[Value]:
        """Return the weights and the bias."""
        return [*self.weights, self.bias]


class Layer(Module):
    """A row of neurons that all receive the same inputs.

    Each neuron has its own weights, so each one learns to respond to a different
    pattern in the inputs. The layer's output is the list of all their outputs.
    """

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        rng: random.Random,
        activation: Activation,
    ) -> None:
        """Create n_outputs neurons that each take n_inputs inputs and share an activation."""
        self.neurons = [Neuron(n_inputs, rng, activation) for _ in range(n_outputs)]

    def __call__(self, x: list[Value]) -> list[Value]:
        """Feed x to every neuron and return their outputs in order."""
        return [neuron(x) for neuron in self.neurons]

    def parameters(self) -> list[Value]:
        """Return the parameters of every neuron, flattened into one list."""
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP(Module):
    """A multi-layer perceptron: layers applied one after another.

    Each layer's outputs become the next layer's inputs. The layers between the input
    and the final layer are called hidden layers.
    """

    def __init__(
        self,
        n_inputs: int,
        layer_sizes: list[int],
        rng: random.Random,
        hidden_activation: Activation,
        output_activation: Activation,
    ) -> None:
        """Build the layers from a list of sizes.

        For n_inputs=8 and layer_sizes=[8, 8, 1] the layers are 8 to 8, 8 to 8 and
        8 to 1. Hidden layers use hidden_activation. The last layer uses
        output_activation, which is usually different: for regression it is
        Identity, so the output is not squashed into a fixed range.
        """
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
        """Run x through every layer in turn and return the final layer's outputs."""
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list[Value]:
        """Return the parameters of every layer, flattened into one list."""
        return [p for layer in self.layers for p in layer.parameters()]