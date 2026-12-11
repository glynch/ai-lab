"""Train an MLP on the California housing dataset with the NumPy tensor engine.

This is the same problem as `foundations/scripts/train_housing.py`: load a CSV, split it,
standardise it, build an MLP and train it with SGD, printing the loss each epoch. The
difference is the engine. There, every number was a `Value` and an epoch took about 22
seconds. Here a batch is a few array operations, so compare the epoch times.

The CSV is not part of this project. The sibling `datafetch` project downloads it, and
this script is pointed at the file with `--csv`.

Losses are on the standardised scale, where always predicting the mean scores about
1.0. The final line converts the test loss back into dollars. NumPy's random generator
produces different numbers from Python's `random` module, so the same `--seed` gives a
different split and different starting weights than in `foundations`. The losses should
land in the same region, not match digit for digit.

Example:
    uv run python scripts/train_housing.py \
        --csv ../datafetch/data/california_housing/california_housing.csv \
        --max-rows 0 --epochs 10
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np

from tensors.activations import Identity, Tanh
from tensors.data import Dataset, load_csv
from tensors.losses import MeanSquaredError
from tensors.nn import MLP
from tensors.optim import SGD
from tensors.preprocessing import standardize
from tensors.trainer import Trainer

TARGET_COLUMN = "MedHouseVal"
DOLLARS_PER_UNIT = 100_000  # the target is in units of $100,000


def parse_hidden(text: str) -> list[int]:
    """Parse a comma-separated list of hidden layer sizes, such as 8,8.

    Python note: raising `argparse.ArgumentTypeError` from a `type=` function makes
    argparse print a clean usage error instead of a stack trace.
    """
    sizes = [int(part) for part in text.split(",") if part.strip()]
    if not sizes or any(size < 1 for size in sizes):
        raise argparse.ArgumentTypeError("expected positive sizes such as 8,8")
    return sizes


def subsample(dataset: Dataset, max_rows: int, rng: np.random.Generator) -> Dataset:
    """Return a random sample of max_rows examples, or the whole dataset if 0 or larger.

    `rng.choice(..., replace=False)` picks distinct row numbers without repeats, and the
    shared generator makes the sample repeatable from the seed. Indexing both arrays with
    the same numbers keeps each example paired with its target.
    """
    if max_rows <= 0 or max_rows >= len(dataset):
        return dataset
    indices = rng.choice(len(dataset), size=max_rows, replace=False)
    return Dataset(dataset.inputs[indices], dataset.targets[indices])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    `--csv` is required, so this project never has to know where another project keeps
    its data. `datafetch` prints the path when it downloads a dataset. `--dtype` chooses
    the floating-point precision of the model: float32 is PyTorch's default, float64
    matches `foundations`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--csv", type=Path, required=True, help="The housing CSV to train on.")
    parser.add_argument("--hidden", type=parse_hidden, default=[8, 8])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=1000,
        help="Train on a random sample of this many rows; 0 means all rows.",
    )
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load, split and standardise the data, then train and report progress.

    One generator seeded from `--seed` drives the sampling, the split, the weight
    initialisation and the shuffling, so a given seed reproduces a run exactly.
    The hidden layers use `Tanh` and the output layer uses `Identity`, because this
    is regression. The final layer size, `1`, is the single predicted price.
    """
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    dataset = subsample(load_csv(args.csv, TARGET_COLUMN), args.max_rows, rng)
    train, test = dataset.split(args.train_fraction, rng)
    data = standardize(train, test)

    model = MLP(
        data.train.inputs.shape[1],
        [*args.hidden, 1],
        rng,
        Tanh(),
        Identity(),
        dtype=np.dtype(args.dtype),
    )
    trainer = Trainer(model, MeanSquaredError(), SGD(model.parameters(), args.learning_rate))
    # `parameters()` returns one tensor per weight matrix and bias, so count the numbers
    # inside them. In `foundations` every number was its own `Value`, so the count is the
    # same 153 for the same network.
    parameter_count = sum(p.data.size for p in model.parameters())
    print(f"train={len(train)} test={len(test)} parameters={parameter_count} dtype={args.dtype}")
    print("baseline: always predicting the mean gives a loss of about 1.0")

    # Calling `fit` for one epoch at a time lets us time each epoch and evaluate on
    # the test set after it, so we can watch whether the test loss follows the train loss.
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        train_loss = trainer.fit(
            data.train.inputs, data.train.targets, epochs=1, batch_size=args.batch_size, rng=rng
        )[0]
        test_loss = trainer.evaluate(data.test.inputs, data.test.targets)
        elapsed = time.perf_counter() - started
        print(
            f"epoch {epoch:3d}  train {train_loss:.4f}  test {test_loss:.4f}  {elapsed:.1f}s"
        )

    # The loss is a mean of squared errors on the standardised scale. The square root
    # gives a typical error in standard deviations, and multiplying by the target's
    # standard deviation and the unit size converts that back into dollars.
    final_loss = trainer.evaluate(data.test.inputs, data.test.targets)
    rmse = math.sqrt(final_loss) * float(data.target_scaler.stds[0]) * DOLLARS_PER_UNIT
    print(f"test RMSE: about ${rmse:,.0f}")


if __name__ == "__main__":
    main()