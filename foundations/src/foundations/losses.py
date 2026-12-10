"""Loss functions: a single number saying how wrong the predictions are.

Training means making this number smaller. Because the loss is built from `Value`
operations, it is the root of the graph, so calling `backward()` on it gives every
parameter's gradient with respect to the loss.
"""

from abc import ABC, abstractmethod

from foundations.engine import Value


class Loss(ABC):
    """Measures how far predictions are from targets, as a single Value.

    Python note: `__call__` is abstract here, so every loss is used like a function:
    `loss(predictions, targets)`.
    """

    @abstractmethod
    def __call__(self, predictions: list[Value], targets: list[float]) -> Value:
        """Return the loss as a node in the graph, ready for backward()."""


class MeanSquaredError(Loss):
    """The mean of the squared differences between predictions and targets.

    Squaring makes every error positive, so over- and under-predictions cannot cancel,
    and it punishes large errors much more than small ones. It is the usual loss for
    regression, where the target is a number rather than a class.
    """

    def __call__(self, predictions: list[Value], targets: list[float]) -> Value:
        """Return mean((prediction - target)^2) over all pairs.

        `zip(strict=True)` raises an error if the two lists differ in length. The sum
        starts from `Value(0.0)` so the result is a `Value` even for an empty list, and
        dividing by the count turns the total into a mean, so the loss does not grow
        with the batch size.
        """
        squared_errors = [
            (prediction - target) ** 2
            for prediction, target in zip(predictions, targets, strict=True)
        ]
        return sum(squared_errors, Value(0.0)) / len(squared_errors)