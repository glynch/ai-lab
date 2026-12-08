import random
from pathlib import Path

import pytest

from foundations.data import Dataset, load_csv, xor


def numbered_dataset(size: int) -> Dataset:
    return Dataset(
        inputs=[[float(i)] for i in range(size)],
        targets=[float(i) for i in range(size)],
    )


def test_xor_has_four_examples_with_matching_targets() -> None:
    dataset = xor()

    assert len(dataset) == 4
    assert dataset.targets == [-1.0, 1.0, 1.0, -1.0]


def test_dataset_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        Dataset(inputs=[[0.0]], targets=[0.0, 1.0])


def test_load_csv_splits_features_from_the_target_column(tmp_path: Path) -> None:
    path = tmp_path / "houses.csv"
    path.write_text("size,age,price\n100.0,5.0,300.0\n80.0,20.0,200.0\n", encoding="utf-8")
    dataset = load_csv(path, "price")

    assert dataset.inputs == [[100.0, 5.0], [80.0, 20.0]]
    assert dataset.targets == [300.0, 200.0]


def test_load_csv_rejects_a_missing_target_column(tmp_path: Path) -> None:
    path = tmp_path / "houses.csv"
    path.write_text("size,age\n100.0,5.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no column named"):
        load_csv(path, "price")


def test_split_sizes_follow_the_fraction() -> None:
    train, test = numbered_dataset(10).split(0.8, random.Random(0))

    assert len(train) == 8
    assert len(test) == 2


def test_split_keeps_every_example_exactly_once() -> None:
    train, test = numbered_dataset(10).split(0.7, random.Random(0))

    assert sorted(train.targets + test.targets) == [float(i) for i in range(10)]


def test_split_keeps_inputs_paired_with_their_targets() -> None:
    train, _ = numbered_dataset(10).split(0.7, random.Random(0))

    assert train.inputs == [[target] for target in train.targets]


def test_same_seed_gives_the_same_split() -> None:
    first, _ = numbered_dataset(10).split(0.7, random.Random(42))
    second, _ = numbered_dataset(10).split(0.7, random.Random(42))

    assert first.targets == second.targets


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.5, 1.5])
def test_split_rejects_a_fraction_outside_zero_and_one(fraction: float) -> None:
    with pytest.raises(ValueError):
        numbered_dataset(10).split(fraction, random.Random(0))