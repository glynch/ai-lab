from abc import ABC, abstractmethod

from foundations.engine import Value


class Loss(ABC):
    """Measures how far predictions are from targets, as a single Value."""

    @abstractmethod
    def __call__(self, predictions: list[Value], targets: list[float]) -> Value:
        """Return the loss as a node in the graph, ready for backward()."""


class MeanSquaredError(Loss):
    """The mean of the squared differences between predictions and targets."""

    def __call__(self, predictions: list[Value], targets: list[float]) -> Value:
        squared_errors = [
            (prediction - target) ** 2
            for prediction, target in zip(predictions, targets, strict=True)
        ]
        return sum(squared_errors, Value(0.0)) / len(squared_errors)