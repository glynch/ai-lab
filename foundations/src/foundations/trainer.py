"""The training loop: forward pass, loss, backward pass, parameter update, repeat.

The trainer ties together the pieces built so far. The model makes predictions, the loss
scores them, `backward()` computes gradients, and the optimizer uses them to improve the
parameters. It is written for a model with a single output, such as regression.
"""

import random

from foundations.data import Dataset
from foundations.engine import Value
from foundations.losses import Loss
from foundations.nn import MLP
from foundations.optim import Optimizer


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

    def _predict(self, inputs: list[list[float]]) -> list[Value]:
        """Run the model on each row and return its single output per row.

        Each plain number is wrapped in a `Value` so the computation is recorded in
        the graph. The model returns a list of outputs, and `[0]` takes the only one.

        Python note: a leading underscore marks a method as internal by convention.
        Python does not enforce it, unlike Java's `private`.
        """
        return [self.model([Value(x) for x in row])[0] for row in inputs]

    def train_batch(self, inputs: list[list[float]], targets: list[float]) -> float:
        """Run one forward pass, backward pass and parameter update; return the loss.

        The order matters. Gradients accumulate, so they are cleared first. The loss is
        then computed (forward), differentiated (backward) and the optimizer moves the
        parameters. The returned loss is the one from before the update.
        """
        self.model.zero_grad()
        loss = self.loss(self._predict(inputs), targets)
        loss.backward()
        self.optimizer.step()
        return loss.data

    def evaluate(self, dataset: Dataset) -> float:
        """Return the loss on a dataset without changing any parameters.

        This is how we measure data the model was not trained on. It never calls
        `backward()` or `step()`, so nothing is learned from it. The forward pass still
        builds a graph, which is simply thrown away.
        """
        return self.loss(self._predict(dataset.inputs), dataset.targets).data

    def fit(
        self,
        dataset: Dataset,
        epochs: int,
        batch_size: int,
        rng: random.Random,
    ) -> list[float]:
        """Train for the given number of epochs; return the mean loss of each epoch.

        An epoch is one pass over the whole dataset. Each epoch the rows are shuffled,
        so the batches differ every time and the model cannot learn from the order
        of the data. They are then fed in mini-batches: one parameter update per batch,
        which gives many updates per epoch and keeps each step cheap.

        The last batch can be smaller than the rest, so each batch's loss is weighted
        by its size before averaging. The recorded value is the loss seen during
        training, measured before each update, not a fresh evaluation at the end of
        the epoch.
        """
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be at least 1")
        history: list[float] = []
        for _ in range(epochs):
            order = list(range(len(dataset)))
            rng.shuffle(order)
            total = 0.0
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                loss = self.train_batch(
                    [dataset.inputs[i] for i in batch],
                    [dataset.targets[i] for i in batch],
                )
                total += loss * len(batch)
            history.append(total / len(dataset))
        return history