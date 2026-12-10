"""Datasets: the examples a model learns from.

A dataset is a list of input vectors and one target per vector. This module also holds
the two ways the project gets data: a tiny built-in problem (XOR) and a loader for CSV
files such as the California housing data.
"""

import csv
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Dataset:
    """Training examples: one input vector and one target per example.

    Python note: `@dataclass` generates `__init__`, `__eq__` and `__repr__` from the
    field declarations. `frozen=True` forbids reassigning the fields afterwards. The
    lists themselves can still be changed, so treat them as read-only too.
    """

    inputs: list[list[float]]
    targets: list[float]

    def __post_init__(self) -> None:
        """Check that every input has a target.

        A dataclass calls this right after the generated `__init__`, so a mismatched
        dataset can never exist.
        """
        if len(self.inputs) != len(self.targets):
            raise ValueError("inputs and targets must have the same length")

    def __len__(self) -> int:
        """Return the number of examples, so `len(dataset)` works."""
        return len(self.inputs)

    def split(self, train_fraction: float, rng: random.Random) -> tuple["Dataset", "Dataset"]:
        """Shuffle the examples, then return (train, test) parts.

        The model is trained on the first part and judged on the second, which it has
        never seen. Judging on the training data would reward memorising it. Shuffling
        first matters because files are often ordered, and an ordered split would give
        the two parts different kinds of examples. The random generator is passed in so
        a seed makes the split repeatable.
        """
        if not 0.0 < train_fraction < 1.0:
            raise ValueError("train_fraction must be between 0 and 1, exclusive")
        order = list(range(len(self)))
        rng.shuffle(order)
        cut = int(len(order) * train_fraction)
        if cut == 0 or cut == len(order):
            raise ValueError("split would leave the train or test part empty")
        train_indices, test_indices = order[:cut], order[cut:]
        return self._select(train_indices), self._select(test_indices)

    def _select(self, indices: list[int]) -> "Dataset":
        """Return a new dataset holding only the examples at the given positions."""
        return Dataset(
            inputs=[self.inputs[i] for i in indices],
            targets=[self.targets[i] for i in indices],
        )


def xor() -> Dataset:
    """The XOR function with outputs of -1 and 1, matching the range of tanh.

    XOR is the classic test for a network: no single straight line separates the 1s
    from the -1s, so a model with no hidden layer cannot learn it. Using -1 and 1
    instead of 0 and 1 lets a tanh output reach both targets.
    """
    return Dataset(
        inputs=[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        targets=[-1.0, 1.0, 1.0, -1.0],
    )


def load_csv(path: Path, target_column: str) -> Dataset:
    """Read a CSV with a header row; every column except target_column is a feature.

    `csv.DictReader` returns each row as a dictionary keyed by the header names, so
    columns are found by name rather than position. Every value is converted with
    `float`, so a non-numeric cell raises an error. `newline=""` is what the csv module
    asks for when opening files, so it can handle line breaks inside quoted cells.
    """
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        if columns is None or target_column not in columns:
            raise ValueError(f"{path} has no column named {target_column!r}")
        feature_columns = [column for column in columns if column != target_column]
        inputs: list[list[float]] = []
        targets: list[float] = []
        for row in reader:
            inputs.append([float(row[column]) for column in feature_columns])
            targets.append(float(row[target_column]))
    return Dataset(inputs=inputs, targets=targets)