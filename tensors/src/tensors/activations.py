"""Activation functions: the nonlinearity applied after each layer's matrix product.

Each activation is a small class with the same `apply` method, so a network can be built
with any of them without changing its code (the strategy pattern, as in `foundations`).

The difference from `foundations` is the input. There, an activation received one
neuron's weighted sum. Here it receives a whole array, such as a batch of 32 rows by 8
columns, and applies the function to every element at once. The work is done by the
`Tensor` operations, so the gradients come for free.
"""

from abc import ABC, abstractmethod

from tensors.tensor import Tensor


class Activation(ABC):
    """A nonlinearity applied element by element to a layer's output.

    Without one, a stack of linear layers is still just one linear function.

    Python note: `ABC` marks an abstract base class. A subclass that does not implement
    every `@abstractmethod` cannot be instantiated, like a Java abstract class.
    """

    @abstractmethod
    def apply(self, x: Tensor) -> Tensor:
        """Return the activation of x as a new node in the graph."""


class Tanh(Activation):
    """Squashes every element into the range -1 to 1."""

    def apply(self, x: Tensor) -> Tensor:
        """Return tanh(x), element by element."""
        return x.tanh()


class ReLU(Activation):
    """Passes positive elements through and clips negative elements to zero."""

    def apply(self, x: Tensor) -> Tensor:
        """Return max(0, x), element by element."""
        return x.relu()


class Identity(Activation):
    """Leaves the tensor unchanged, for a linear output such as regression."""

    def apply(self, x: Tensor) -> Tensor:
        """Return x itself, adding no new node."""
        return x