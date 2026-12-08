from abc import ABC, abstractmethod

from foundations.engine import Value


class Optimizer(ABC):
    """Updates parameters in place using their gradients."""

    def __init__(self, parameters: list[Value]) -> None:
        self.parameters = parameters

    @abstractmethod
    def step(self) -> None:
        """Apply one update to every parameter."""


class SGD(Optimizer):
    """Stochastic gradient descent: move each parameter against its gradient."""

    def __init__(self, parameters: list[Value], learning_rate: float) -> None:
        super().__init__(parameters)
        self.learning_rate = learning_rate

    def step(self) -> None:
        for parameter in self.parameters:
            parameter.data -= self.learning_rate * parameter.grad