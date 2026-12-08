import pytest

from foundations.data import Dataset
from foundations.preprocessing import Standardizer, standardize


def test_transform_gives_zero_mean_and_unit_deviation() -> None:
    rows = [[1.0, 10.0], [3.0, 10.0]]
    standardizer = Standardizer.fit(rows)

    assert standardizer.means == [2.0, 10.0]
    assert standardizer.transform(rows) == [[-1.0, 0.0], [1.0, 0.0]]


def test_constant_column_maps_to_zero_without_dividing_by_zero() -> None:
    standardizer = Standardizer.fit([[5.0], [5.0]])

    assert standardizer.transform([[5.0]]) == [[0.0]]


def test_inverse_transform_recovers_the_original_values() -> None:
    rows = [[1.0, 200.0], [4.0, 100.0], [7.0, 300.0]]
    standardizer = Standardizer.fit(rows)
    recovered = standardizer.inverse_transform(standardizer.transform(rows))

    for original_row, recovered_row in zip(rows, recovered, strict=True):
        assert recovered_row == pytest.approx(original_row)


def test_fit_rejects_no_rows() -> None:
    with pytest.raises(ValueError):
        Standardizer.fit([])


def test_standardize_scales_train_and_test_with_the_train_statistics() -> None:
    train = Dataset(inputs=[[0.0], [2.0]], targets=[0.0, 2.0])
    test = Dataset(inputs=[[4.0]], targets=[4.0])
    result = standardize(train, test)

    assert result.train.inputs == [[-1.0], [1.0]]
    assert result.train.targets == [-1.0, 1.0]
    assert result.test.inputs == [[3.0]]
    assert result.test.targets == [3.0]


def test_target_scaler_converts_predictions_back_to_the_original_scale() -> None:
    train = Dataset(inputs=[[0.0], [2.0]], targets=[100.0, 300.0])
    result = standardize(train, train)

    assert result.target_scaler.inverse_transform([[1.0]]) == [[300.0]]