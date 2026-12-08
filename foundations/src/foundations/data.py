import csv
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Dataset:
    """Training examples: one input vector and one target per example."""

    inputs: list[list[float]]
    targets: list[float]

    def __post_init__(self) -> None:
        if len(self.inputs) != len(self.targets):
            raise ValueError("inputs and targets must have the same length")

    def __len__(self) -> int:
        return len(self.inputs)

    def split(self, train_fraction: float, rng: random.Random) -> tuple["Dataset", "Dataset"]:
        """Shuffle the examples, then return (train, test) parts."""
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
        return Dataset(
            inputs=[self.inputs[i] for i in indices],
            targets=[self.targets[i] for i in indices],
        )


def xor() -> Dataset:
    """The XOR function with outputs of -1 and 1, matching the range of tanh."""
    return Dataset(
        inputs=[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        targets=[-1.0, 1.0, 1.0, -1.0],
    )


def load_csv(path: Path, target_column: str) -> Dataset:
    """Read a CSV with a header row; every column except target_column is a feature."""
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