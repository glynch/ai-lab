"""Activation functions: the nonlinearity inside each neuron.

Each activation is a small class with the same `apply` method, so a network can be built
with any of them without changing its code (the strategy pattern). The work is done by
operations on `Value`, so gradients come for free.
"""

from abc import ABC, abstractmethod

from foundations.engine import Value


class Activation(ABC):
    """A nonlinearity applied to a neuron's weighted sum.

    Without one, a stack of layers is still just one linear function. The nonlinearity
    is what lets a deeper network represent curved relationships.
    """

    @abstractmethod
    def apply(self, x: Value) -> Value:
        """Return the activation of x as a new node in the graph."""


class Tanh(Activation):
    """Squashes values into the range -1 to 1.

    Smooth and centred on zero. Its gradient shrinks towards zero for large positive
    or negative inputs, which can slow learning in deep networks.
    """

    def apply(self, x: Value) -> Value:
        """Return tanh(x)."""
        return x.tanh()


class ReLU(Activation):
    """Passes positive values through and clips negative values to zero.

    Cheap to compute and its gradient does not shrink for positive inputs. A neuron
    whose input is always negative outputs zero with zero gradient and stops learning.
    """

    def apply(self, x: Value) -> Value:
        """Return max(0, x)."""
        return x.relu()


class Identity(Activation):
    """Leaves the value unchanged, for a linear output.

    Used on the output layer of a regression network, so predictions are not limited
    to a fixed range such as tanh's -1 to 1.
    """

    def apply(self, x: Value) -> Value:
        """Return x itself, adding no new node."""
        return x