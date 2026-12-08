import random

from foundations.data import Dataset
from foundations.engine import Value
from foundations.losses import Loss
from foundations.nn import MLP
from foundations.optim import Optimizer


class Trainer:
    """Runs training and evaluation for a single-output model."""

    def __init__(self, model: MLP, loss: Loss, optimizer: Optimizer) -> None:
        self.model = model
        self.loss = loss
        self.optimizer = optimizer

    def _predict(self, inputs: list[list[float]]) -> list[Value]:
        return [self.model([Value(x) for x in row])[0] for row in inputs]

    def train_batch(self, inputs: list[list[float]], targets: list[float]) -> float:
        """Run one forward pass, backward pass and parameter update; return the loss."""
        self.model.zero_grad()
        loss = self.loss(self._predict(inputs), targets)
        loss.backward()
        self.optimizer.step()
        return loss.data

    def evaluate(self, dataset: Dataset) -> float:
        """Return the loss on a dataset without changing any parameters."""
        return self.loss(self._predict(dataset.inputs), dataset.targets).data

    def fit(
        self,
        dataset: Dataset,
        epochs: int,
        batch_size: int,
        rng: random.Random,
    ) -> list[float]:
        """Train for the given number of epochs; return the mean loss of each epoch."""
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