"""Datasets: the examples a model learns from, held as arrays.

In `foundations` a dataset was a list of rows, each a list of floats. Here the whole
dataset is two arrays, so a batch is picked out with one index operation and goes straight
into a matrix product.

Shapes used throughout, for a dataset of `n` examples:

    inputs   (n, features)    one row per example
    targets  (n, 1)           a column, to match the model's (n, 1) output
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tensors.tensor import FloatArray


@dataclass(frozen=True, eq=False)
class Dataset:
    """Training examples: one input row and one target per example.

    Python note: `@dataclass` generates `__init__` and `__repr__` from the field
    declarations, and `frozen=True` forbids reassigning the fields afterwards. The arrays
    themselves can still be changed, so treat them as read-only too. `eq=False` turns off
    the generated `__eq__`, because comparing two dataclasses compares their fields, and
    `==` on two NumPy arrays returns an array of answers, not a single True or False.
    """

    inputs: FloatArray
    targets: FloatArray

    def __post_init__(self) -> None:
        """Check the shapes, so a malformed dataset can never exist.

        A dataclass calls this right after the generated `__init__`. The targets must be
        a column, not a flat array. This matters because the loss compares them with the
        model's (n, 1) output, and a flat (n,) target would silently broadcast into an
        (n, n) array instead.
        """
        if self.inputs.ndim != 2:
            raise ValueError(f"inputs must have shape (n, features), got {self.inputs.shape}")
        if self.targets.ndim != 2 or self.targets.shape[1] != 1:
            raise ValueError(f"targets must have shape (n, 1), got {self.targets.shape}")
        if len(self.inputs) != len(self.targets):
            raise ValueError("inputs and targets must have the same number of rows")

    def __len__(self) -> int:
        """Return the number of examples, so `len(dataset)` works."""
        return len(self.inputs)

    def split(self, train_fraction: float, rng: np.random.Generator) -> tuple["Dataset", "Dataset"]:
        """Shuffle the examples, then return (train, test) parts.

        The model is trained on the first part and judged on the second, which it has
        never seen. Judging on the training data would reward memorising it. Shuffling
        first matters because files are often ordered, and an ordered split would give
        the two parts different kinds of examples. The random generator is passed in so
        a seed makes the split repeatable.
        """
        if not 0.0 < train_fraction < 1.0:
            raise ValueError("train_fraction must be between 0 and 1, exclusive")
        order = rng.permutation(len(self))
        cut = int(len(order) * train_fraction)
        if cut == 0 or cut == len(order):
            raise ValueError("split would leave the train or test part empty")
        return self._select(order[:cut]), self._select(order[cut:])

    def _select(self, indices: np.ndarray[tuple[int], np.dtype[np.intp]]) -> "Dataset":
        """Return a new dataset holding only the examples at the given positions.

        Indexing an array with an array of positions picks those rows in that order and
        copies them. The same indices are used for inputs and targets, so each example
        stays paired with its target.
        """
        return Dataset(self.inputs[indices], self.targets[indices])


def load_csv(path: Path, target_column: str) -> Dataset:
    """Read a CSV with a header row; every column except target_column is a feature.

    The header is read with the `csv` module to find where the target column is, then
    `np.loadtxt` reads all the numbers in one call. That replaces the row-by-row loop in
    `foundations`. Every cell must be a number, or loading raises an error.

    `newline=""` is what the csv module asks for when opening files, so it can handle
    line breaks inside quoted cells.
    """
    with path.open(newline="", encoding="utf-8") as stream:
        header = next(csv.reader(stream), None)
    if header is None or target_column not in header:
        raise ValueError(f"{path} has no column named {target_column!r}")
    table = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2, dtype=np.float64, encoding="utf-8")
    target_index = header.index(target_column)
    feature_indices = [i for i in range(len(header)) if i != target_index]
    # A list of column numbers keeps the column dimension, so the targets come out as
    # (n, 1). A single number, `table[:, target_index]`, would flatten them to (n,).
    return Dataset(table[:, feature_indices], table[:, [target_index]])