"""Loss functions: a single number saying how wrong the predictions are.

Training means making this number smaller. Because the loss is built from `Tensor`
operations, it is the root of the graph, so calling `backward()` on it gives every
parameter's gradient with respect to the loss.

The difference from `foundations` is that predictions and targets are whole arrays, so
the loss is computed for a full batch in a few array operations, not one example at a time.
"""

from abc import ABC, abstractmethod

from tensors.tensor import FloatArray, Tensor


class Loss(ABC):
    """Measures how far predictions are from targets, as a single Tensor.

    Python note: `__call__` is abstract here, so every loss is used like a function:
    `loss(predictions, targets)`.
    """

    @abstractmethod
    def __call__(self, predictions: Tensor, targets: FloatArray) -> Tensor:
        """Return the loss as a single-value node in the graph, ready for backward()."""


class MeanSquaredError(Loss):
    """The mean of the squared differences between predictions and targets."""

    def __call__(self, predictions: Tensor, targets: FloatArray) -> Tensor:
        """Return mean((prediction - target)^2) over every element.

        The shapes must match exactly. This check matters because NumPy would otherwise
        broadcast: predictions of shape (32, 1) minus targets of shape (32,) silently
        becomes a (32, 32) array of every prediction against every target. The loss would
        still be a number, just a wrong one, and nothing would warn you.

        The targets are plain data, not something to learn, so they are wrapped in a
        `Tensor` with the predictions' dtype and no gradient is ever used from them.
        """
        if predictions.shape != targets.shape:
            raise ValueError(
                f"predictions have shape {predictions.shape} but targets have shape "
                f"{targets.shape}; reshape the targets to match"
            )
        difference = predictions - Tensor(targets, dtype=predictions.data.dtype)
        return (difference**2).mean()