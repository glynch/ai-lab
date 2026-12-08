import statistics
from dataclasses import dataclass

from foundations.data import Dataset


class Standardizer:
    """Rescales each column to mean 0 and standard deviation 1."""

    def __init__(self, means: list[float], stds: list[float]) -> None:
        self.means = means
        self.stds = stds

    @classmethod
    def fit(cls, rows: list[list[float]]) -> "Standardizer":
        """Learn each column's mean and standard deviation from rows."""
        if not rows:
            raise ValueError("cannot fit a Standardizer on no rows")
        columns = list(zip(*rows, strict=True))
        means = [statistics.fmean(column) for column in columns]
        # A constant column has a standard deviation of 0; use 1 so it maps to 0.
        stds = [statistics.pstdev(column) or 1.0 for column in columns]
        return cls(means, stds)

    def transform(self, rows: list[list[float]]) -> list[list[float]]:
        """Standardise rows using the learned means and deviations."""
        return [
            [(value - mean) / std for value, mean, std in zip(row, self.means, self.stds, strict=True)]
            for row in rows
        ]

    def inverse_transform(self, rows: list[list[float]]) -> list[list[float]]:
        """Undo transform, returning values to their original scale."""
        return [
            [value * std + mean for value, mean, std in zip(row, self.means, self.stds, strict=True)]
            for row in rows
        ]


@dataclass(frozen=True)
class Standardized:
    """Train and test data on a standardised scale, plus the scalers that made it."""

    train: Dataset
    test: Dataset
    feature_scaler: Standardizer
    target_scaler: Standardizer


def standardize(train: Dataset, test: Dataset) -> Standardized:
    """Fit scalers on the training data only, then apply them to both parts."""
    feature_scaler = Standardizer.fit(train.inputs)
    target_scaler = Standardizer.fit([[target] for target in train.targets])

    def apply(dataset: Dataset) -> Dataset:
        return Dataset(
            inputs=feature_scaler.transform(dataset.inputs),
            targets=[row[0] for row in target_scaler.transform([[t] for t in dataset.targets])],
        )

    return Standardized(apply(train), apply(test), feature_scaler, target_scaler)