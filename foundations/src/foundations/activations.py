from abc import ABC, abstractmethod

from foundations.engine import Value


class Activation(ABC):
    """A nonlinearity applied to a neuron's weighted sum."""

    @abstractmethod
    def apply(self, x: Value) -> Value:
        """Return the activation of x as a new node in the graph."""


class Tanh(Activation):
    """Squashes values into the range -1 to 1."""

    def apply(self, x: Value) -> Value:
        return x.tanh()


class ReLU(Activation):
    """Passes positive values through and clips negative values to zero."""

    def apply(self, x: Value) -> Value:
        return x.relu()


class Identity(Activation):
    """Leaves the value unchanged, for a linear output."""

    def apply(self, x: Value) -> Value:
        return x