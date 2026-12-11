import numpy as np
import pytest

from tensors.data import Dataset
from tensors.preprocessing import Standardizer, standardize

RNG = np.random.default_rng(0)


def test_fit_learns_one_mean_and_one_deviation_per_column() -> None:
    rows = np.array([[1.0, 10.0], [3.0, 10.0], [5.0, 40.0]])

    scaler = Standardizer.fit(rows)

    np.testing.assert_allclose(scaler.means, [3.0, 20.0])
    np.testing.assert_allclose(scaler.stds, [np.sqrt(8 / 3), np.sqrt(200.0)])


def test_the_deviation_is_the_population_one() -> None:
    scaler = Standardizer.fit(np.array([[0.0], [2.0]]))

    assert scaler.stds[0] == 1.0


def test_transform_gives_mean_zero_and_deviation_one() -> None:
    rows = RNG.normal(loc=50.0, scale=7.0, size=(200, 3))

    scaled = Standardizer.fit(rows).transform(rows)

    np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled.std(axis=0), 1.0)


def test_inverse_transform_undoes_transform() -> None:
    rows = RNG.normal(loc=5.0, scale=3.0, size=(20, 4))
    scaler = Standardizer.fit(rows)

    np.testing.assert_allclose(scaler.inverse_transform(scaler.transform(rows)), rows)


def test_a_constant_column_maps_to_zero_instead_of_dividing_by_zero() -> None:
    rows = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])
    scaler = Standardizer.fit(rows)

    assert scaler.stds[0] == 1.0
    np.testing.assert_array_equal(scaler.transform(rows)[:, 0], [0.0, 0.0, 0.0])


def test_fit_rejects_an_empty_table() -> None:
    with pytest.raises(ValueError, match="at least one row"):
        Standardizer.fit(np.zeros((0, 3)))


def test_fit_rejects_a_flat_array() -> None:
    with pytest.raises(ValueError, match="table"):
        Standardizer.fit(np.zeros(3))


def test_a_float32_table_stays_float32() -> None:
    rows = np.ones((4, 2), dtype=np.float32) * np.array([1.0, 2.0], dtype=np.float32)

    scaler = Standardizer.fit(rows)

    assert scaler.stds.dtype == np.float32
    assert scaler.transform(rows).dtype == np.float32


def make_split() -> tuple[Dataset, Dataset]:
    train = Dataset(
        np.array([[1.0, 100.0], [3.0, 300.0], [5.0, 500.0]]),
        np.array([[10.0], [20.0], [30.0]]),
    )
    test = Dataset(np.array([[7.0, 700.0]]), np.array([[40.0]]))
    return train, test


def test_standardize_fits_the_scalers_on_the_training_data_only() -> None:
    train, test = make_split()

    result = standardize(train, test)

    np.testing.assert_allclose(result.feature_scaler.means, [3.0, 300.0])
    np.testing.assert_allclose(result.target_scaler.means, [20.0])
    np.testing.assert_allclose(result.train.inputs.mean(axis=0), 0.0, atol=1e-12)
    # The test row is scaled with the training statistics, so it is not centred itself.
    assert result.test.inputs[0, 0] > 1.0


def test_standardize_keeps_the_target_a_column() -> None:
    train, test = make_split()

    result = standardize(train, test)

    assert result.train.targets.shape == (3, 1)
    assert result.test.targets.shape == (1, 1)


def test_the_target_scaler_converts_predictions_back_to_real_units() -> None:
    train, test = make_split()
    result = standardize(train, test)

    restored = result.target_scaler.inverse_transform(result.test.targets)

    np.testing.assert_allclose(restored, test.targets)