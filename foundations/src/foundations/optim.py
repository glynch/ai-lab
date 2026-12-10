"""Optimizers: the rule for turning gradients into parameter updates.

The backward pass only computes gradients. An optimizer decides how to use them. Keeping
this separate from the network means a different rule can be swapped in without touching
the model or the training loop.
"""

from abc import ABC, abstractmethod

from foundations.engine import Value


class Optimizer(ABC):
    """Updates parameters in place using their gradients."""

    def __init__(self, parameters: list[Value]) -> None:
        """Keep the list of parameters to update, usually `model.parameters()`."""
        self.parameters = parameters

    @abstractmethod
    def step(self) -> None:
        """Apply one update to every parameter."""


class SGD(Optimizer):
    """Stochastic gradient descent: move each parameter against its gradient.

    The gradient points in the direction that increases the loss, so we step the
    opposite way. The learning rate sets the step size: too large and the loss
    overshoots and bounces around, too small and training crawls.

    "Stochastic" refers to the data, not to this class: the gradient comes from a random
    mini-batch rather than the whole dataset, so each step is a noisy estimate of the
    true direction. The batching is done by the trainer.
    """

    def __init__(self, parameters: list[Value], learning_rate: float) -> None:
        """Store the parameters (via the base class) and the learning rate.

        Python note: `super().__init__(...)` runs the parent class's constructor,
        like `super(...)` in Java.
        """
        super().__init__(parameters)
        self.learning_rate = learning_rate

    def step(self) -> None:
        """Change each parameter by -learning_rate * gradient.

        This edits `data` in place and leaves `grad` alone. Clearing the gradients is
        the model's job (`zero_grad`), done before the next backward pass.
        """
        for parameter in self.parameters:
            parameter.data -= self.learning_rate * parameter.grad