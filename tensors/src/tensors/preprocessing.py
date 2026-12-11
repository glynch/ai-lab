"""Rescaling data so a network can learn from it.

Real columns live on very different scales. In the housing data one column is a few
units wide and another is in the thousands. A network with random starting weights
handles that badly, because the large column dominates every weighted sum. Standardising
puts each column on the same footing: mean 0 and standard deviation 1.

The difference from `foundations` is that there is no loop. The mean and standard
deviation of every column come from one call each, and rescaling is one expression that
NumPy applies to the whole array at once, using broadcasting.
"""

from dataclasses import dataclass

import numpy as np

from tensors.data import Dataset
from tensors.tensor import FloatArray


class Standardizer:
    """Rescales each column to mean 0 and standard deviation 1.

    Each value becomes (value - mean) / std. The means and deviations are stored, so
    the same scaling can be applied to new data and undone later. Both are arrays with
    one entry per column.
    """

    def __init__(self, means: FloatArray, stds: FloatArray) -> None:
        """Store one mean and one standard deviation per column."""
        self.means = means
        self.stds = stds

    @classmethod
    def fit(cls, rows: FloatArray) -> "Standardizer":
        """Learn each column's mean and standard deviation from rows of shape (n, columns).

        Python note: a `@classmethod` receives the class (`cls`) instead of an
        instance. It is used here as an alternative constructor, like a static
        factory method in Java.

        `axis=0` means "down the rows", so the result has one number per column. The
        standard deviation is the population one (`ddof=0`, dividing by n), which is
        what `foundations` uses, so the two projects scale data identically.
        """
        if rows.ndim != 2 or len(rows) == 0:
            raise ValueError("cannot fit a Standardizer without a table of at least one row")
        means = rows.mean(axis=0)
        stds = rows.std(axis=0)
        # A constant column has a standard deviation of 0, which would divide by zero.
        # Use 1 instead, so the column maps to 0 rather than to NaN.
        stds = np.where(stds == 0.0, 1.0, stds).astype(rows.dtype)
        return cls(means, stds)

    def transform(self, rows: FloatArray) -> FloatArray:
        """Standardise rows using the learned means and deviations.

        `rows` has shape (n, columns) and the means have shape (columns,). NumPy
        broadcasts the means across every row, so no loop is needed.
        """
        return (rows - self.means) / self.stds

    def inverse_transform(self, rows: FloatArray) -> FloatArray:
        """Undo transform, returning values to their original scale.

        This is how predictions made on the standardised target are turned back into
        real units, such as house prices.
        """
        return rows * self.stds + self.means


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

    The target is standardised as well as the inputs. It is a (n, 1) column, so the
    same `Standardizer` handles it as a table with one column. That is why the loss is
    reported on a standardised scale, where always predicting the mean scores about 1.0.
    """
    feature_scaler = Standardizer.fit(train.inputs)
    target_scaler = Standardizer.fit(train.targets)

    def apply(dataset: Dataset) -> Dataset:
        """Scale one dataset's inputs and targets with the scalers fitted above."""
        return Dataset(
            feature_scaler.transform(dataset.inputs),
            target_scaler.transform(dataset.targets),
        )

    return Standardized(apply(train), apply(test), feature_scaler, target_scaler)