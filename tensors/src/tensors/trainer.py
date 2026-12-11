"""The training loop: forward pass, loss, backward pass, parameter update, repeat.

The trainer ties together the pieces built so far. The model makes predictions, the loss
scores them, `backward()` computes gradients, and the optimizer uses them to improve the
parameters. It is written for a model with a single output, such as regression.

The difference from `foundations` is the batch. There, a batch was a list of rows that
the model processed one at a time. Here a batch is one slice of an array, and the model
processes all of its rows in a single forward pass.
"""

import numpy as np

from tensors.losses import Loss
from tensors.nn import MLP
from tensors.optim import Optimizer
from tensors.tensor import FloatArray, Tensor


class Trainer:
    """Runs training and evaluation for a single-output model."""

    def __init__(self, model: MLP, loss: Loss, optimizer: Optimizer) -> None:
        """Bring together the model, the loss and the optimizer.

        The optimizer must have been created from this model's parameters, otherwise
        it would update values the model does not use.
        """
        self.model = model
        self.loss = loss
        self.optimizer = optimizer

    def _predict(self, inputs: FloatArray) -> Tensor:
        """Run the model on a batch of rows and return its predictions as a Tensor.

        The inputs are wrapped with the same dtype as the model's parameters, so a
        float32 model is not silently promoted to float64 by float64 data.

        Python note: a leading underscore marks a method as internal by convention.
        Python does not enforce it, unlike Java's `private`.
        """
        dtype = self.model.parameters()[0].data.dtype
        return self.model(Tensor(inputs, dtype=dtype))

    def train_batch(self, inputs: FloatArray, targets: FloatArray) -> float:
        """Run one forward pass, backward pass and parameter update; return the loss.

        The order matters. Gradients accumulate, so they are cleared first. The loss is
        then computed (forward), differentiated (backward) and the optimizer moves the
        parameters. The returned loss is the one from before the update.
        """
        self.model.zero_grad()
        loss = self.loss(self._predict(inputs), targets)
        loss.backward()
        self.optimizer.step()
        return float(loss.data)

    def evaluate(self, inputs: FloatArray, targets: FloatArray) -> float:
        """Return the loss on some data without changing any parameters.

        This is how we measure data the model was not trained on. It never calls
        `backward()` or `step()`, so nothing is learned from it. The forward pass still
        builds a graph, which is simply thrown away.
        """
        return float(self.loss(self._predict(inputs), targets).data)

    def fit(
        self,
        inputs: FloatArray,
        targets: FloatArray,
        epochs: int,
        batch_size: int,
        rng: np.random.Generator,
    ) -> list[float]:
        """Train for the given number of epochs; return the mean loss of each epoch.

        An epoch is one pass over all the rows. Each epoch the row order is shuffled, so
        the batches differ every time. A batch is then a slice of that order, used to
        pick rows out of the arrays (`inputs[batch]`). Picking rows with an index array
        copies them, which is fine here because a batch is small.

        The last batch can be smaller than the rest, so each batch's loss is weighted by
        its size before averaging. The recorded value is the loss seen during training,
        measured before each update, not a fresh evaluation at the end of the epoch.
        """
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be at least 1")
        if len(inputs) != len(targets):
            raise ValueError("inputs and targets must have the same number of rows")
        history: list[float] = []
        for _ in range(epochs):
            order = rng.permutation(len(inputs))
            total = 0.0
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                total += self.train_batch(inputs[batch], targets[batch]) * len(batch)
            history.append(total / len(inputs))
        return history