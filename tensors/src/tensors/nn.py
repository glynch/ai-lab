"""A small neural network library built on the `Tensor` engine.

The pieces nest as they did in `foundations`: an `MLP` is a list of layers. The big
change is the layer. There, a `Layer` was a list of `Neuron` objects, each holding its
own weights and looped over one at a time. Here a `Linear` layer holds one weight
matrix, and a single matrix product computes every neuron for every row of the batch.

Shapes used throughout, for a batch of `n` rows:

    inputs   (n, n_inputs)
    weights  (n_inputs, n_outputs)    one column per neuron
    bias     (n_outputs,)             one number per neuron
    outputs  (n, n_outputs)
"""

import numpy as np
from numpy.typing import DTypeLike

from tensors.activations import Activation
from tensors.tensor import Tensor


class Module:
    """Base class for anything that owns trainable parameters.

    Python note: unlike `foundations`, this base class is not abstract. A subclass
    overrides `parameters`, and a module with no parameters of its own can rely on
    the empty default.
    """

    def parameters(self) -> list[Tensor]:
        """Return every trainable Tensor this module owns, including those of submodules."""
        return []

    def zero_grad(self) -> None:
        """Reset the gradient of every parameter to zero.

        Gradients accumulate (`+=`) in the engine, so they must be cleared before each
        new backward pass, otherwise the previous step's gradients are added in. The
        array is cleared in place with `fill`, which keeps its shape and dtype.
        """
        for parameter in self.parameters():
            parameter.grad.fill(0.0)


class Linear(Module):
    """A fully connected layer: activation(x @ weights + bias).

    This replaces the `Neuron` and `Layer` classes of `foundations`. Column j of the
    weight matrix holds the weights of neuron j, so one matrix product evaluates every
    neuron on every row at once.
    """

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        rng: np.random.Generator,
        activation: Activation,
        dtype: DTypeLike = np.float64,
    ) -> None:
        """Create a layer with random weights and a zero bias.

        Weights start as random numbers in -1 to 1, as in `foundations`, so the two
        projects can be compared like for like. If all weights started equal, every
        neuron would compute the same thing and receive the same gradient. The bias
        can safely start at zero.

        Python note: NumPy's random numbers come from a `Generator`, created with
        `np.random.default_rng(seed)`. It is passed in, like `random.Random` in
        `foundations`, so that a seed reproduces a run.
        """
        self.weights = Tensor(rng.uniform(-1.0, 1.0, size=(n_inputs, n_outputs)), dtype=dtype)
        self.bias = Tensor(np.zeros(n_outputs), dtype=dtype)
        self.activation = activation

    def __call__(self, x: Tensor) -> Tensor:
        """Apply the layer to a batch x of shape (n, n_inputs).

        The bias has shape (n_outputs,) and the product has shape (n, n_outputs). The
        addition broadcasts the bias across every row, and the backward pass sums its
        gradient over the rows (see `_unbroadcast` in `tensor.py`).
        """
        return self.activation.apply(x @ self.weights + self.bias)

    def parameters(self) -> list[Tensor]:
        """Return the weight matrix and the bias."""
        return [self.weights, self.bias]


class MLP(Module):
    """A multi-layer perceptron: layers applied one after another.

    Each layer's outputs become the next layer's inputs. The layers between the input
    and the final layer are called hidden layers.
    """

    def __init__(
        self,
        n_inputs: int,
        layer_sizes: list[int],
        rng: np.random.Generator,
        hidden_activation: Activation,
        output_activation: Activation,
        dtype: DTypeLike = np.float64,
    ) -> None:
        """Build the layers from a list of sizes.

        For n_inputs=8 and layer_sizes=[8, 8, 1] the layers are 8 to 8, 8 to 8 and
        8 to 1. Hidden layers use hidden_activation. The last layer uses
        output_activation, which for regression is Identity so the output is not
        squashed into a fixed range. All parameters use the given dtype.
        """
        sizes = [n_inputs, *layer_sizes]
        last = len(layer_sizes) - 1
        self.layers = [
            Linear(
                sizes[i],
                sizes[i + 1],
                rng,
                output_activation if i == last else hidden_activation,
                dtype,
            )
            for i in range(len(layer_sizes))
        ]

    def __call__(self, x: Tensor) -> Tensor:
        """Run a batch x of shape (n, n_inputs) through every layer in turn."""
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list[Tensor]:
        """Return the parameters of every layer, flattened into one list."""
        return [p for layer in self.layers for p in layer.parameters()]