import random

import pytest

from foundations.activations import Identity, Tanh
from foundations.data import xor
from foundations.losses import MeanSquaredError
from foundations.nn import MLP
from foundations.optim import SGD
from foundations.trainer import Trainer


def make_trainer() -> Trainer:
    model = MLP(2, [4, 1], random.Random(0), Tanh(), Identity())
    return Trainer(model, MeanSquaredError(), SGD(model.parameters(), learning_rate=0.1))


def test_training_reduces_the_loss() -> None:
    trainer = make_trainer()
    dataset = xor()
    before = trainer.evaluate(dataset)
    for _ in range(100):
        trainer.train_batch(dataset.inputs, dataset.targets)

    assert trainer.evaluate(dataset) < before


def test_train_batch_returns_the_loss_before_the_update() -> None:
    trainer = make_trainer()
    dataset = xor()
    expected = trainer.evaluate(dataset)

    assert trainer.train_batch(dataset.inputs, dataset.targets) == pytest.approx(expected)


def test_evaluate_does_not_change_the_parameters() -> None:
    trainer = make_trainer()
    before = [p.data for p in trainer.model.parameters()]
    trainer.evaluate(xor())

    assert [p.data for p in trainer.model.parameters()] == before


def test_fit_returns_one_loss_per_epoch_and_the_loss_falls() -> None:
    trainer = make_trainer()
    history = trainer.fit(xor(), epochs=50, batch_size=2, rng=random.Random(0))

    assert len(history) == 50
    assert history[-1] < history[0]


def test_fit_is_reproducible_with_the_same_seeds() -> None:
    first = make_trainer().fit(xor(), epochs=5, batch_size=2, rng=random.Random(1))
    second = make_trainer().fit(xor(), epochs=5, batch_size=2, rng=random.Random(1))

    assert first == second


@pytest.mark.parametrize(("epochs", "batch_size"), [(0, 2), (3, 0)])
def test_fit_rejects_non_positive_epochs_or_batch_size(epochs: int, batch_size: int) -> None:
    with pytest.raises(ValueError):
        make_trainer().fit(xor(), epochs=epochs, batch_size=batch_size, rng=random.Random(0))