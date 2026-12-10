"""Rescaling data so a network can learn from it.

Real columns live on very different scales. In the housing data one column is a few
units wide and another is in the thousands. A network with random starting weights
handles that badly, because the large column dominates every weighted sum and the
gradients end up lopsided. Standardising puts each column on the same footing: mean 0
and standard deviation 1.
"""

import statistics
from dataclasses import dataclass

from foundations.data import Dataset


class Standardizer:
    """Rescales each column to mean 0 and standard deviation 1.

    Each value becomes (value - mean) / std. The means and deviations are stored, so
    the same scaling can be applied to new data and undone later.
    """

    def __init__(self, means: list[float], stds: list[float]) -> None:
        """Store one mean and one standard deviation per column."""
        self.means = means
        self.stds = stds

    @classmethod
    def fit(cls, rows: list[list[float]]) -> "Standardizer":
        """Learn each column's mean and standard deviation from rows.

        Python note: a `@classmethod` receives the class (`cls`) instead of an
        instance. It is used here as an alternative constructor, like a static
        factory method in Java.

        `zip(*rows)` turns rows into columns: the `*` unpacks the list into separate
        arguments, and zip then groups the first items, the second items, and so on.
        """
        if not rows:
            raise ValueError("cannot fit a Standardizer on no rows")
        columns = list(zip(*rows, strict=True))
        means = [statistics.fmean(column) for column in columns]
        # A constant column has a standard deviation of 0; use 1 so it maps to 0.
        # `or` works here because 0.0 counts as false in Python.
        stds = [statistics.pstdev(column) or 1.0 for column in columns]
        return cls(means, stds)

    def transform(self, rows: list[list[float]]) -> list[list[float]]:
        """Standardise rows using the learned means and deviations."""
        return [
            [(value - mean) / std for value, mean, std in zip(row, self.means, self.stds, strict=True)]
            for row in rows
        ]

    def inverse_transform(self, rows: list[list[float]]) -> list[list[float]]:
        """Undo transform, returning values to their original scale.

        This is how predictions made on the standardised target are turned back into
        real units, such as house prices.
        """
        return [
            [value * std + mean for value, mean, std in zip(row, self.means, self.stds, strict=True)]
            for row in rows
        ]


@dataclass(frozen=True)
class Standardized:
    """Train and test data on a standardised scale, plus the scalers that made it.

    The scalers are kept so that new inputs can be scaled the same way and predictions
    can be converted back to the original units.
    """

    train: Dataset
    test: Dataset
    feature_scaler: Standardizer
    target_scaler: Standardizer


def standardize(train: Dataset, test: Dataset) -> Standardized:
    """Fit scalers on the training data only, then apply them to both parts.

    The test set stands in for data the model has never seen. If its mean and spread
    were used to fit the scalers, information about it would leak into training and
    the test result would look better than it should. So the scalers learn from the
    training part alone and are then applied to the test part unchanged.

    The target is standardised as well as the inputs. That is why the loss is reported
    on a standardised scale, where always predicting the mean scores about 1.0.
    """
    feature_scaler = Standardizer.fit(train.inputs)
    target_scaler = Standardizer.fit([[target] for target in train.targets])

    def apply(dataset: Dataset) -> Dataset:
        """Scale one dataset's inputs and targets with the scalers fitted above."""
        return Dataset(
            inputs=feature_scaler.transform(dataset.inputs),
            targets=[row[0] for row in target_scaler.transform([[t] for t in dataset.targets])],
        )

    return Standardized(apply(train), apply(test), feature_scaler, target_scaler)