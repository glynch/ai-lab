import numpy as np
import pytest

from tensors.activations import Identity, Tanh
from tensors.losses import MeanSquaredError
from tensors.nn import MLP
from tensors.optim import SGD
from tensors.trainer import Trainer


def make_trainer(sizes: list[int], learning_rate: float = 0.1, seed: int = 0) -> Trainer:
    model = MLP(1, sizes, np.random.default_rng(seed), Tanh(), Identity())
    return Trainer(model, MeanSquaredError(), SGD(model.parameters(), learning_rate))


def line_data() -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, 32).reshape(-1, 1)
    return x, 2.0 * x + 1.0


def test_train_batch_returns_the_loss_and_changes_the_parameters() -> None:
    trainer = make_trainer([1])
    x, y = line_data()
    before = [p.data.copy() for p in trainer.model.parameters()]

    loss = trainer.train_batch(x, y)

    assert loss > 0
    assert any(
        not np.array_equal(b, p.data) for b, p in zip(before, trainer.model.parameters(), strict=True)
    )


def test_evaluate_changes_nothing() -> None:
    trainer = make_trainer([1])
    x, y = line_data()
    before = [p.data.copy() for p in trainer.model.parameters()]

    trainer.evaluate(x, y)

    for b, p in zip(before, trainer.model.parameters(), strict=True):
        np.testing.assert_array_equal(b, p.data)
        assert not p.grad.any()


def test_evaluate_matches_the_loss_of_a_training_step() -> None:
    trainer = make_trainer([1])
    x, y = line_data()

    expected = trainer.evaluate(x, y)

    assert trainer.train_batch(x, y) == pytest.approx(expected)


def test_fit_returns_one_loss_per_epoch() -> None:
    trainer = make_trainer([1])
    x, y = line_data()

    assert len(trainer.fit(x, y, epochs=3, batch_size=8, rng=np.random.default_rng(1))) == 3


def test_fit_learns_a_straight_line() -> None:
    trainer = make_trainer([1])
    x, y = line_data()

    history = trainer.fit(x, y, epochs=100, batch_size=8, rng=np.random.default_rng(1))

    assert history[-1] < history[0]
    assert history[-1] < 1e-3


def test_a_batch_size_that_does_not_divide_the_rows_still_uses_every_row() -> None:
    trainer = make_trainer([1])
    x, y = line_data()

    history = trainer.fit(x, y, epochs=2, batch_size=5, rng=np.random.default_rng(1))

    assert len(history) == 2
    assert all(np.isfinite(history))


def test_a_batch_size_larger_than_the_data_is_one_batch() -> None:
    trainer = make_trainer([1])
    x, y = line_data()

    assert len(trainer.fit(x, y, epochs=1, batch_size=1000, rng=np.random.default_rng(1))) == 1


def test_the_same_seed_gives_the_same_history() -> None:
    x, y = line_data()

    a = make_trainer([4, 1]).fit(x, y, epochs=3, batch_size=8, rng=np.random.default_rng(5))
    b = make_trainer([4, 1]).fit(x, y, epochs=3, batch_size=8, rng=np.random.default_rng(5))

    assert a == b


def test_fit_rejects_a_bad_epoch_or_batch_size() -> None:
    trainer = make_trainer([1])
    x, y = line_data()

    with pytest.raises(ValueError, match="at least 1"):
        trainer.fit(x, y, epochs=0, batch_size=8, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="at least 1"):
        trainer.fit(x, y, epochs=1, batch_size=0, rng=np.random.default_rng(0))


def test_fit_rejects_inputs_and_targets_of_different_length() -> None:
    trainer = make_trainer([1])
    x, y = line_data()

    with pytest.raises(ValueError, match="same number of rows"):
        trainer.fit(x, y[:10], epochs=1, batch_size=8, rng=np.random.default_rng(0))


def test_a_float32_model_trains_on_float64_data_without_promotion() -> None:
    model = MLP(1, [1], np.random.default_rng(0), Tanh(), Identity(), dtype=np.float32)
    trainer = Trainer(model, MeanSquaredError(), SGD(model.parameters(), 0.1))
    x, y = line_data()

    trainer.train_batch(x, y)

    assert all(p.data.dtype == np.float32 for p in model.parameters())