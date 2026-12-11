from pathlib import Path

import numpy as np
import pytest

from tensors.data import Dataset, load_csv


def numbered_dataset(size: int) -> Dataset:
    column = np.arange(size, dtype=np.float64).reshape(-1, 1)
    return Dataset(column, column.copy())


def write_csv(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "houses.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_len_is_the_number_of_examples() -> None:
    assert len(numbered_dataset(7)) == 7


def test_dataset_rejects_mismatched_row_counts() -> None:
    with pytest.raises(ValueError, match="same number of rows"):
        Dataset(np.zeros((3, 2)), np.zeros((2, 1)))


def test_dataset_rejects_inputs_that_are_not_a_table() -> None:
    with pytest.raises(ValueError, match="inputs"):
        Dataset(np.zeros(3), np.zeros((3, 1)))


def test_dataset_rejects_targets_that_are_not_a_column() -> None:
    with pytest.raises(ValueError, match="targets"):
        Dataset(np.zeros((3, 2)), np.zeros(3))


def test_load_csv_splits_features_from_the_target_column(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "size,age,price\n100.0,5.0,300.0\n80.0,20.0,200.0\n")

    dataset = load_csv(path, "price")

    np.testing.assert_array_equal(dataset.inputs, [[100.0, 5.0], [80.0, 20.0]])
    np.testing.assert_array_equal(dataset.targets, [[300.0], [200.0]])


def test_load_csv_finds_a_target_that_is_not_the_last_column(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "price,size,age\n300.0,100.0,5.0\n200.0,80.0,20.0\n")

    dataset = load_csv(path, "price")

    np.testing.assert_array_equal(dataset.inputs, [[100.0, 5.0], [80.0, 20.0]])
    np.testing.assert_array_equal(dataset.targets, [[300.0], [200.0]])


def test_load_csv_keeps_the_shapes_with_a_single_row(tmp_path: Path) -> None:
    dataset = load_csv(write_csv(tmp_path, "size,price\n100.0,300.0\n"), "price")

    assert dataset.inputs.shape == (1, 1)
    assert dataset.targets.shape == (1, 1)


def test_load_csv_reads_float64(tmp_path: Path) -> None:
    dataset = load_csv(write_csv(tmp_path, "a,b\n1,2\n"), "b")

    assert dataset.inputs.dtype == np.float64
    assert dataset.targets.dtype == np.float64


def test_load_csv_rejects_a_missing_target_column(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "size,age\n100.0,5.0\n")

    with pytest.raises(ValueError, match="no column named"):
        load_csv(path, "price")


def test_split_sizes_follow_the_fraction() -> None:
    train, test = numbered_dataset(10).split(0.8, np.random.default_rng(0))

    assert len(train) == 8
    assert len(test) == 2


def test_split_keeps_every_example_exactly_once() -> None:
    train, test = numbered_dataset(10).split(0.7, np.random.default_rng(0))

    seen = np.concatenate([train.targets, test.targets]).ravel()

    assert sorted(seen.tolist()) == [float(i) for i in range(10)]


def test_split_keeps_inputs_paired_with_their_targets() -> None:
    train, test = numbered_dataset(10).split(0.7, np.random.default_rng(0))

    np.testing.assert_array_equal(train.inputs, train.targets)
    np.testing.assert_array_equal(test.inputs, test.targets)


def test_split_shuffles_the_examples() -> None:
    train, _ = numbered_dataset(100).split(0.5, np.random.default_rng(0))

    assert not np.array_equal(train.targets.ravel(), np.sort(train.targets.ravel()))


def test_the_same_seed_gives_the_same_split() -> None:
    first, _ = numbered_dataset(10).split(0.7, np.random.default_rng(42))
    second, _ = numbered_dataset(10).split(0.7, np.random.default_rng(42))

    np.testing.assert_array_equal(first.targets, second.targets)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.5, 1.5])
def test_split_rejects_a_fraction_outside_zero_and_one(fraction: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        numbered_dataset(10).split(fraction, np.random.default_rng(0))


def test_split_rejects_a_fraction_that_leaves_a_part_empty() -> None:
    with pytest.raises(ValueError, match="empty"):
        numbered_dataset(2).split(0.4, np.random.default_rng(0))